"""Phase 3 / Task 7C: Agentic RAG Data Auditor with bounded Python tool calling.

Integrates `rag_retriever.py` (Gemini dense semantic embeddings + TF-IDF offline
fallback) with all seven deterministic tools in `audit_tools.py` behind a
configurable LLM client (`google.genai` Gemini default, replaceable provider
interface for offline/mock testing).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import audit_tools
from rag_retriever import (
    DEFAULT_GEMINI_EMBEDDING_MODEL,
    GeminiEmbeddingBackend,
    RAGRetriever,
    TfidfLexicalBackend,
)

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_GEMINI_LLM_MODEL = "gemini-3.5-flash-lite"
MAX_ALLOWED_ITERATIONS = 5

SYSTEM_PROMPT = """You are the Augle Dataset & Model Evaluation Auditor.

Rules you MUST follow strictly:
1. You have two types of tools:
   - `retrieve_evidence`: retrieves grounded text chunks and metadata from the RAG corpus (`annotations.json`, split manifests, training logs, evaluation reports, `MODEL_SELECTION.md`).
   - Deterministic Python calculation tools (`dataset_stats`, `find_small_boxes`, `training_summary`, `get_eval_metrics`, `check_split_leakage`, `categorize_false_positives`, `analyze_detections`): compute exact counts, bounding-box areas, losses, metrics, leakage checks, and error breakdowns in Python.
2. NEVER do mental arithmetic or invent numbers. Call the appropriate deterministic Python tool whenever exact counts, areas, losses, or evaluation metrics are needed, and use `retrieve_evidence` for qualitative/documentation/per-image evidence.
3. Keep V1 (`CustomCatCenterNet`, primary model) and V2 (`CustomCatNetV2`, experimental comparison) strictly separate, and keep validation and held-out test metrics strictly separate.
4. Clearly separate:
   - **Retrieved Evidence** (citing `chunk_id` and `source_file`)
   - **Deterministic Tool Results** (citing exact tool names, `image_id` / `annotation_id` / `epoch` / metric names, and file paths)
5. Never invent missing metrics or claim that untested behaviors (such as multi-cat overlapping boxes when none exist in the dataset) were verified.
6. If tools/retrieved chunks lack the evidence required to answer, explicitly begin your response with `INSUFFICIENT EVIDENCE:` and state exactly what is missing.
"""


# ---------------------------------------------------------------------------
# Data Structures for Tool Calling & Verification
# ---------------------------------------------------------------------------


@dataclass
class ToolCallRequest:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    call_id: Optional[str] = None


@dataclass
class LLMGenerationResult:
    text: str = ""
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    raw_content: Any = None


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters_schema: Dict[str, Any]
    source_kind: str  # "deterministic_python_tool" | "retrieved_rag_evidence"
    executor: Callable[..., Dict[str, Any]]
    allowed_args: Tuple[str, ...]
    required_args: Tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Configurable LLM Client Interface & Gemini Implementation
# ---------------------------------------------------------------------------


class BaseLLMClient(ABC):
    """Abstract interface allowing Gemini or offline/mock LLM providers."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate(
        self,
        messages: Sequence[Dict[str, Any]],
        tool_specs: Sequence[ToolSpec],
        system_prompt: str,
        allow_tools: bool = True,
    ) -> LLMGenerationResult:
        """Generate assistant text and/or structured tool calls."""


class GeminiLLMClient(BaseLLMClient):
    """Gemini LLM client via `google.genai` SDK using environment credentials."""

    provider_name = "gemini"

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.0,
        client: Optional[Any] = None,
    ) -> None:
        env_model = os.environ.get("AUDITOR_LLM_MODEL") or os.environ.get("GEMINI_LLM_MODEL")
        resolved = model if model is not None else env_model
        self.model_name = str(resolved).strip() if resolved else DEFAULT_GEMINI_LLM_MODEL
        if not self.model_name:
            raise ValueError("Gemini LLM model name cannot be empty.")
        self.temperature = float(temperature)
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY environment variable is not set.")
        from google import genai

        self._client = genai.Client(api_key=api_key)
        return self._client

    @staticmethod
    def _to_genai_tools(tool_specs: Sequence[ToolSpec]) -> List[Any]:
        from google.genai import types

        decls = [
            types.FunctionDeclaration(
                name=spec.name,
                description=spec.description,
                parameters_json_schema=spec.parameters_schema,
            )
            for spec in tool_specs
        ]
        return [types.Tool(function_declarations=decls)]

    @staticmethod
    def _to_genai_contents(messages: Sequence[Dict[str, Any]]) -> List[Any]:
        from google.genai import types

        contents: List[Any] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "model" and msg.get("raw_content") is not None:
                contents.append(msg["raw_content"])
            elif role == "tool_results":
                parts = [
                    types.Part.from_function_response(
                        name=str(tr["name"]),
                        response={"result": tr["result"]},
                    )
                    for tr in msg.get("results", [])
                ]
                contents.append(types.Content(role="user", parts=parts))
            else:
                text = str(msg.get("text", ""))
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
        return contents

    def generate(
        self,
        messages: Sequence[Dict[str, Any]],
        tool_specs: Sequence[ToolSpec],
        system_prompt: str,
        allow_tools: bool = True,
    ) -> LLMGenerationResult:
        from google.genai import types

        client = self._get_client()
        cfg_kwargs: Dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": self.temperature,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if allow_tools and tool_specs:
            cfg_kwargs["tools"] = self._to_genai_tools(tool_specs)

        cfg = types.GenerateContentConfig(**cfg_kwargs)
        resp = client.models.generate_content(
            model=self.model_name,
            contents=self._to_genai_contents(messages),
            config=cfg,
        )

        calls: List[ToolCallRequest] = []
        raw_calls = getattr(resp, "function_calls", None) or []
        for fc in raw_calls:
            args = dict(fc.args) if getattr(fc, "args", None) is not None else {}
            calls.append(
                ToolCallRequest(
                    name=str(fc.name),
                    arguments=args,
                    call_id=getattr(fc, "id", None),
                )
            )

        raw_content = None
        cands = getattr(resp, "candidates", None) or []
        if cands:
            raw_content = getattr(cands[0], "content", None)

        text_parts: List[str] = []
        if raw_content is not None and getattr(raw_content, "parts", None):
            for part in raw_content.parts:
                ptxt = getattr(part, "text", None)
                if ptxt:
                    text_parts.append(str(ptxt))
        text = "\n".join(text_parts).strip() or str(getattr(resp, "text", "") or "").strip()

        return LLMGenerationResult(text=text, tool_calls=calls, raw_content=raw_content)


def build_llm_client(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> BaseLLMClient:
    """Create configured LLM client from args/environment without touching secrets."""
    prov = (provider or os.environ.get("AUDITOR_LLM_PROVIDER") or DEFAULT_LLM_PROVIDER).strip().lower()
    if prov == "gemini":
        return GeminiLLMClient(model=model, temperature=temperature)
    raise ValueError(f"Unsupported LLM provider {prov!r}. Supported: 'gemini' (or pass a BaseLLMClient).")


# ---------------------------------------------------------------------------
# Tool Registry (All 7 audit_tools + RAG retrieve_evidence)
# ---------------------------------------------------------------------------


def build_tool_registry(
    project_root: Path,
    retriever: RAGRetriever,
) -> Dict[str, ToolSpec]:
    """Register the 7 deterministic audit tools plus RAG `retrieve_evidence`."""

    def _exec_dataset_stats() -> Dict[str, Any]:
        return audit_tools.dataset_stats(project_root=project_root)

    def _exec_find_small_boxes(max_rel_area: float = 0.05) -> Dict[str, Any]:
        return audit_tools.find_small_boxes(max_rel_area=max_rel_area, project_root=project_root)

    def _exec_training_summary(model_version: str = "v1") -> Dict[str, Any]:
        return audit_tools.training_summary(model_version=model_version, project_root=project_root)

    def _exec_get_eval_metrics(model_version: str = "v1", split: str = "validation") -> Dict[str, Any]:
        return audit_tools.get_eval_metrics(model_version=model_version, split=split, project_root=project_root)

    def _exec_check_split_leakage() -> Dict[str, Any]:
        return audit_tools.check_split_leakage(project_root=project_root)

    def _exec_categorize_false_positives(model_version: str = "v1", split: str = "validation") -> Dict[str, Any]:
        return audit_tools.categorize_false_positives(model_version=model_version, split=split, project_root=project_root)

    def _exec_analyze_detections(
        image_id: int,
        model_version: str = "v1",
        split: Optional[str] = None,
    ) -> Dict[str, Any]:
        return audit_tools.analyze_detections(
            image_id=image_id,
            model_version=model_version,
            split=split,
            project_root=project_root,
        )

    def _exec_retrieve_evidence(
        query: str,
        top_k: int = 5,
        model_version: Optional[str] = None,
        split: Optional[str] = None,
        source_type: Optional[str] = None,
        image_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        return retriever.retrieve(
            query=query,
            top_k=top_k,
            model_version=model_version,
            split=split,
            source_type=source_type,
            image_id=image_id,
        )

    specs = [
        ToolSpec(
            name="retrieve_evidence",
            description=(
                "Retrieve relevant evidence chunks and metadata from the RAG corpus "
                "(dataset summaries, docs, training windows, evaluation reports, per-image records)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query describing the needed evidence."},
                    "top_k": {"type": "integer", "description": "Number of chunks to return (default 5)."},
                    "model_version": {"type": "string", "enum": ["v1", "v2"], "description": "Optional filter: v1 or v2."},
                    "split": {
                        "type": "string",
                        "enum": ["train", "validation", "test"],
                        "description": "Optional split filter.",
                    },
                    "source_type": {"type": "string", "description": "Optional chunk source_type filter."},
                    "image_id": {"type": "integer", "description": "Optional integer image_id filter."},
                },
                "required": ["query"],
            },
            source_kind="retrieved_rag_evidence",
            executor=_exec_retrieve_evidence,
            allowed_args=("query", "top_k", "model_version", "split", "source_type", "image_id"),
            required_args=("query",),
        ),
        ToolSpec(
            name="dataset_stats",
            description="Compute total images, annotations, positive/negative balance, class distribution, and split counts from COCO JSON.",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            source_kind="deterministic_python_tool",
            executor=_exec_dataset_stats,
            allowed_args=(),
        ),
        ToolSpec(
            name="find_small_boxes",
            description="Compute COCO bbox areas and identify boxes with relative_area <= max_rel_area.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "max_rel_area": {
                        "type": "number",
                        "description": "Relative area threshold in (0.0, 1.0], e.g. 0.05 for 5%.",
                    }
                },
                "required": ["max_rel_area"],
            },
            source_kind="deterministic_python_tool",
            executor=_exec_find_small_boxes,
            allowed_args=("max_rel_area",),
            required_args=("max_rel_area",),
        ),
        ToolSpec(
            name="training_summary",
            description="Read training_history.csv for V1 or V2 and return best/final epochs and loss component trends.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "model_version": {"type": "string", "enum": ["v1", "v2"], "description": "Model version: v1 or v2."}
                },
                "required": ["model_version"],
            },
            source_kind="deterministic_python_tool",
            executor=_exec_training_summary,
            allowed_args=("model_version",),
            required_args=("model_version",),
        ),
        ToolSpec(
            name="get_eval_metrics",
            description="Read saved evaluation_summary.json metrics (TP/FP/FN/P/R/F1/AP50/AP75/mAP/latency) for V1 or V2 on validation or test split.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "model_version": {"type": "string", "enum": ["v1", "v2"], "description": "Model version: v1 or v2."},
                    "split": {
                        "type": "string",
                        "enum": ["validation", "test"],
                        "description": "Evaluation split: validation or test.",
                    },
                },
                "required": ["model_version", "split"],
            },
            source_kind="deterministic_python_tool",
            executor=_exec_get_eval_metrics,
            allowed_args=("model_version", "split"),
            required_args=("model_version", "split"),
        ),
        ToolSpec(
            name="check_split_leakage",
            description="Inspect audit reports and split manifests for exact and near-duplicate cross-split leakage.",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            source_kind="deterministic_python_tool",
            executor=_exec_check_split_leakage,
            allowed_args=(),
        ),
        ToolSpec(
            name="categorize_false_positives",
            description="Categorize saved false positives (negative-image background vs poorly localized vs duplicates) from detection_errors.json.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "model_version": {"type": "string", "enum": ["v1", "v2"], "description": "Model version: v1 or v2."},
                    "split": {
                        "type": "string",
                        "enum": ["validation", "test"],
                        "description": "Evaluation split: validation or test.",
                    },
                },
                "required": ["model_version", "split"],
            },
            source_kind="deterministic_python_tool",
            executor=_exec_categorize_false_positives,
            allowed_args=("model_version", "split"),
            required_args=("model_version", "split"),
        ),
        ToolSpec(
            name="analyze_detections",
            description="Return ground truth, saved predictions, matched IoUs, and FP/FN details for a specific image_id.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "image_id": {"type": "integer", "description": "Integer image ID to inspect."},
                    "model_version": {"type": "string", "enum": ["v1", "v2"], "description": "Model version: v1 or v2."},
                    "split": {
                        "type": "string",
                        "enum": ["validation", "test"],
                        "description": "Optional split hint ('validation' or 'test').",
                    },
                },
                "required": ["image_id", "model_version"],
            },
            source_kind="deterministic_python_tool",
            executor=_exec_analyze_detections,
            allowed_args=("image_id", "model_version", "split"),
            required_args=("image_id", "model_version"),
        ),
    ]
    return {s.name: s for s in specs}


# ---------------------------------------------------------------------------
# Grounding, Citation & Numerical Claim Verification Helpers
# ---------------------------------------------------------------------------


def _collect_numbers_from_obj(obj: Any, out: List[float], parent_key: Optional[str] = None) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        f = float(obj)
        if math.isfinite(f):
            out.append(f)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            # Skip non-metric path/identifier fields so version strings/filenames don't pollute numeric grounding
            if k in ("chunk_id", "source_file", "file_name", "checkpoint_path", "model_name", "architecture_version"):
                continue
            _collect_numbers_from_obj(v, out, parent_key=str(k))
        return
    if isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers_from_obj(v, out, parent_key=parent_key)
        return
    if isinstance(obj, str):
        # Extract standalone numbers only (never digits embedded inside identifiers like v1, img_001, AP50)
        for m in re.finditer(r"(?<![a-zA-Z0-9_.\-])(-?\d+(?:\.\d+)?)(?![a-zA-Z0-9_.\-])", obj):
            try:
                f = float(m.group(1))
                if math.isfinite(f):
                    out.append(f)
            except ValueError:
                pass


def _collect_strings_from_obj(obj: Any, out: List[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_strings_from_obj(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_strings_from_obj(v, out)


def validate_numerical_claims(
    answer_text: str,
    tool_results: Sequence[Dict[str, Any]],
    retrieved_chunks: Sequence[Dict[str, Any]],
    tool_arguments: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Check numeric literals in answer_text against tool outputs and retrieved evidence."""
    observed_vals: List[float] = []
    _collect_numbers_from_obj(list(tool_results), observed_vals)
    _collect_numbers_from_obj(list(retrieved_chunks), observed_vals)
    _collect_numbers_from_obj(list(tool_arguments), observed_vals)

    # Expand with percentage representations (0.56 -> 56.0) and rounded forms
    grounded_pool: set[float] = set()
    for v in observed_vals:
        grounded_pool.add(v)
        if 0.0 <= abs(v) <= 1.0:
            grounded_pool.add(v * 100.0)

    # Ignore version tokens (V1, V2), 50:95 / @0.50 / @0.75 metric names, markdown headings/lists like "1."
    cleaned = re.sub(r"\b[vV][12]\b", " ", answer_text)
    cleaned = re.sub(r"(?m)^\s*\d+[\.\)]\s+", " ", cleaned)
    cleaned = re.sub(r"\b(?:AP|mAP|IoU|at)@?0?\.\d+(?::0?\.\d+)?\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:epoch|iteration|step|top)s?\s*[:#]?\s*", " ", cleaned, flags=re.IGNORECASE)

    # Extract explicit percentages (with '%') and standalone numeric tokens (with optional commas)
    token_matches = list(re.finditer(r"(?<![a-zA-Z_])(\d[\d,]*(?:\.\d+)?)(%?)", cleaned))
    checked: List[Dict[str, Any]] = []
    unverified: List[Dict[str, Any]] = []

    for m in token_matches:
        raw_num = m.group(1).replace(",", "")
        is_pct = bool(m.group(2))
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue

        matched_ref: Optional[float] = None
        is_int_token = ("." not in raw_num) and (not is_pct)
        if is_int_token:
            tol = 0.0
        elif is_pct:
            tol = 0.15
        else:
            tol = max(0.006, 0.005 * max(1.0, abs(val)))

        for ref in grounded_pool:
            if is_int_token:
                if abs(val - ref) <= 1e-9:
                    matched_ref = ref
                    break
            else:
                if abs(val - ref) <= tol:
                    matched_ref = ref
                    break

        entry = {
            "token": m.group(0),
            "value": val,
            "verified": matched_ref is not None,
            "matched_evidence_value": round(matched_ref, 6) if matched_ref is not None else None,
        }
        checked.append(entry)
        if matched_ref is None:
            unverified.append(entry)

    return {
        "checked_numbers_count": len(checked),
        "verified_numbers_count": len(checked) - len(unverified),
        "unverified_numbers": unverified,
        "all_numbers_grounded": len(unverified) == 0,
    }


def validate_citations(
    answer_text: str,
    tool_results: Sequence[Dict[str, Any]],
    retrieved_chunks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify cited files, chunk IDs, and image IDs in answer_text against collected evidence."""
    valid_strings: List[str] = []
    _collect_strings_from_obj(list(tool_results), valid_strings)
    _collect_strings_from_obj(list(retrieved_chunks), valid_strings)
    corpus_blob = " ".join(valid_strings)

    valid_chunk_ids = {str(ch.get("chunk_id")) for ch in retrieved_chunks if ch.get("chunk_id")}
    cited_files = sorted(set(re.findall(r"[a-zA-Z0-9_\-./\\]+\.(?:json|csv|md|pth|txt)", answer_text)))
    cited_chunks = sorted(
        set(
            re.findall(
                r"\b(?:dataset_summary_overview|dataset_audit_leakage_and_boxes|annotation_quality_and_collision_limitations|"
                r"split_summary_[a-z]+|small_box_img_\d+_ann_\d+|small_boxes_summary_le_5pct|image_record_\d+|"
                r"training_summary_v[12]|training_epochs_v[12]_\d+_\d+|architecture_config_v[12]|"
                r"preprocessing_config_summary|model_selection_sec_\d+|eval_summary_v[12]_[a-z]+|"
                r"threshold_sweep_v[12]_[a-z]+|detection_errors_v[12]_[a-z]+|negative_analysis_v[12]_[a-z]+|"
                r"eval_image_v[12]_[a-z]+_\d+|comparison_[a-z]+_sec_\d+)\b",
                answer_text,
            )
        )
    )

    verified_citations: List[Dict[str, str]] = []
    unverified_citations: List[Dict[str, str]] = []

    for fref in cited_files:
        norm_f = fref.replace("\\", "/")
        if norm_f in corpus_blob or Path(norm_f).name in corpus_blob:
            verified_citations.append({"type": "source_file", "ref": norm_f})
        else:
            unverified_citations.append({"type": "source_file", "ref": norm_f})

    for cid in cited_chunks:
        if cid in valid_chunk_ids:
            verified_citations.append({"type": "chunk_id", "ref": cid})
        else:
            unverified_citations.append({"type": "chunk_id", "ref": cid})

    has_any_evidence = bool(retrieved_chunks) or any(
        isinstance(tr.get("result"), dict) and tr["result"].get("status") not in ("error", "invalid_arguments")
        for tr in tool_results
    )

    return {
        "has_evidence_references": len(verified_citations) > 0 or has_any_evidence,
        "verified_citations": verified_citations,
        "unverified_citations": unverified_citations,
        "all_citations_valid": len(unverified_citations) == 0,
    }


def build_evidence_summary(
    retrieved_chunks: Sequence[Dict[str, Any]],
    tool_computed_results: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build explicit structured citations from retrieved chunks and executed tools."""
    refs: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for ch in retrieved_chunks:
        meta = ch.get("metadata", {})
        cid = str(ch.get("chunk_id") or meta.get("chunk_id") or "")
        key = f"rag:{cid}"
        if key not in seen:
            seen.add(key)
            refs.append(
                {
                    "origin": "retrieved_rag_evidence",
                    "chunk_id": cid,
                    "source_file": meta.get("source_file"),
                    "source_type": meta.get("source_type"),
                    "model_version": meta.get("model_version"),
                    "split": meta.get("split"),
                    "image_id": meta.get("image_id"),
                    "evidence_ids": meta.get("evidence_ids"),
                }
            )

    for tr in tool_computed_results:
        tname = str(tr.get("tool_name"))
        res = tr.get("result", {})
        ev = res.get("evidence") if isinstance(res, dict) else None
        refs.append(
            {
                "origin": "deterministic_python_tool",
                "tool_name": tname,
                "arguments": tr.get("arguments"),
                "status": res.get("status") if isinstance(res, dict) else None,
                "evidence": ev,
            }
        )
    return refs


# ---------------------------------------------------------------------------
# Agentic RAG Data Auditor
# ---------------------------------------------------------------------------


class AugleDataAuditor:
    """Agentic RAG + Python Tool-Calling Auditor with bounded 5-step execution."""

    def __init__(
        self,
        project_root: Optional[Union[str, Path]] = None,
        retriever: Optional[RAGRetriever] = None,
        llm_client: Optional[BaseLLMClient] = None,
        index_dir: Optional[Union[str, Path]] = None,
        use_gemini_embeddings: Optional[bool] = None,
        max_iterations: int = MAX_ALLOWED_ITERATIONS,
    ) -> None:
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or not (1 <= max_iterations <= MAX_ALLOWED_ITERATIONS):
            raise ValueError(f"max_iterations must be an integer in [1, {MAX_ALLOWED_ITERATIONS}], got {max_iterations!r}.")

        self.project_root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
        self.max_iterations = int(max_iterations)
        self.retriever = self._init_retriever(
            retriever=retriever,
            index_dir=index_dir,
            use_gemini_embeddings=use_gemini_embeddings,
        )
        self.llm_client = llm_client or build_llm_client()
        self.tool_registry = build_tool_registry(self.project_root, self.retriever)

    def _init_retriever(
        self,
        retriever: Optional[RAGRetriever],
        index_dir: Optional[Union[str, Path]],
        use_gemini_embeddings: Optional[bool],
    ) -> RAGRetriever:
        if retriever is not None:
            return retriever

        has_api_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        prefer_gemini = use_gemini_embeddings if use_gemini_embeddings is not None else has_api_key

        if prefer_gemini:
            target_dir = Path(index_dir) if index_dir is not None else (self.project_root / "results" / "rag_index")
            return RAGRetriever.load_or_build(
                index_dir=target_dir,
                project_root=self.project_root,
                backend=GeminiEmbeddingBackend(),
                fallback_to_tfidf=True,
            )

        tfidf_dir = Path(index_dir) if index_dir is not None else (self.project_root / "results" / "rag_index_tfidf")
        return RAGRetriever.load_or_build(
            index_dir=tfidf_dir,
            project_root=self.project_root,
            backend=TfidfLexicalBackend(),
            fallback_to_tfidf=False,
        )

    def _execute_tool_call(self, call: ToolCallRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        spec = self.tool_registry.get(call.name)
        if spec is None:
            return {
                "tool_name": call.name,
                "source_kind": "unknown",
                "arguments": call.arguments,
                "status": "unknown_tool",
                "result": {
                    "status": "error",
                    "error": f"Unknown tool '{call.name}'. Available tools: {sorted(self.tool_registry.keys())}",
                },
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        if not isinstance(call.arguments, dict):
            return {
                "tool_name": call.name,
                "source_kind": spec.source_kind,
                "arguments": call.arguments,
                "status": "invalid_arguments",
                "result": {
                    "status": "invalid_arguments",
                    "error": f"Tool arguments must be a JSON object/dict, got {type(call.arguments).__name__}.",
                },
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        unknown_keys = sorted(set(call.arguments.keys()) - set(spec.allowed_args))
        missing_keys = [k for k in spec.required_args if k not in call.arguments or call.arguments[k] is None]
        if unknown_keys or missing_keys:
            return {
                "tool_name": call.name,
                "source_kind": spec.source_kind,
                "arguments": call.arguments,
                "status": "invalid_arguments",
                "result": {
                    "status": "invalid_arguments",
                    "error": (
                        f"Invalid arguments for '{call.name}': "
                        f"unknown={unknown_keys}, missing_required={missing_keys}."
                    ),
                },
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        try:
            # Bind project_root cleanly; validate types inside each tool
            sig = inspect.signature(spec.executor)
            kwargs = {k: v for k, v in call.arguments.items() if k in sig.parameters}
            result = spec.executor(**kwargs)
            status = str(result.get("status", "ok")) if isinstance(result, dict) else "ok"
        except (ValueError, TypeError) as exc:
            result = {"status": "invalid_arguments", "error": str(exc)}
            status = "invalid_arguments"
        except Exception as exc:
            result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            status = "error"

        return {
            "tool_name": call.name,
            "source_kind": spec.source_kind,
            "arguments": call.arguments,
            "status": status,
            "result": result,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def ask(self, question: str) -> Dict[str, Any]:
        """Answer a natural-language audit query via bounded LLM tool-calling + RAG."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        q_clean = question.strip()

        specs = list(self.tool_registry.values())
        messages: List[Dict[str, Any]] = [{"role": "user", "text": q_clean}]
        tool_calls_log: List[Dict[str, Any]] = []
        retrieved_evidence: List[Dict[str, Any]] = []
        seen_chunk_ids: set[str] = set()
        tool_computed_results: List[Dict[str, Any]] = []

        final_text = ""
        iterations_used = 0
        iteration_limit_reached = False

        for step in range(1, self.max_iterations + 1):
            iterations_used = step
            gen = self.llm_client.generate(
                messages=messages,
                tool_specs=specs,
                system_prompt=SYSTEM_PROMPT,
                allow_tools=True,
            )

            if not gen.tool_calls:
                final_text = gen.text.strip()
                break

            messages.append({"role": "model", "text": gen.text, "raw_content": gen.raw_content, "tool_calls": gen.tool_calls})

            step_responses: List[Dict[str, Any]] = []
            for tc in gen.tool_calls:
                exec_rec = self._execute_tool_call(tc)
                exec_rec["iteration"] = step
                tool_calls_log.append(exec_rec)
                step_responses.append({"name": tc.name, "result": exec_rec["result"]})

                if tc.name == "retrieve_evidence":
                    res_dict = exec_rec.get("result", {})
                    if isinstance(res_dict, dict):
                        for ch in res_dict.get("results", []):
                            if isinstance(ch, dict):
                                cid = str(ch.get("chunk_id") or "")
                                if cid not in seen_chunk_ids:
                                    seen_chunk_ids.add(cid)
                                    retrieved_evidence.append(ch)
                else:
                    tool_computed_results.append(
                        {
                            "tool_name": tc.name,
                            "arguments": tc.arguments,
                            "status": exec_rec["status"],
                            "result": exec_rec["result"],
                        }
                    )

            messages.append({"role": "tool_results", "results": step_responses})

            if step == self.max_iterations:
                iteration_limit_reached = True
                # One final synthesis turn with tools disabled to avoid dropping collected findings
                final_gen = self.llm_client.generate(
                    messages=messages + [{"role": "user", "text": "Tool call budget reached. Summarize strictly from the evidence collected above without calling tools."}],
                    tool_specs=[],
                    system_prompt=SYSTEM_PROMPT,
                    allow_tools=False,
                )
                final_text = final_gen.text.strip()

        if not final_text:
            final_text = (
                "INSUFFICIENT EVIDENCE: The model returned an empty response or exhausted the tool budget "
                "without producing grounded findings."
            )

        is_insufficient = (
            final_text.upper().startswith("INSUFFICIENT EVIDENCE")
            or (
                len(retrieved_evidence) == 0
                and not any(
                    isinstance(tr.get("result"), dict)
                    and tr["result"].get("status") in ("ok", "partial", "partial_evidence")
                    for tr in tool_computed_results
                )
            )
        )

        # Validate citations and numerical claims strictly against collected outputs
        tool_args_list = [tr["arguments"] for tr in tool_computed_results if isinstance(tr.get("arguments"), dict)]
        cit_val = validate_citations(final_text, tool_computed_results, retrieved_evidence)
        num_val = validate_numerical_claims(final_text, tool_computed_results, retrieved_evidence, tool_args_list)
        citations = build_evidence_summary(retrieved_evidence, tool_computed_results)

        status = "iteration_limit_reached" if iteration_limit_reached else ("insufficient_evidence" if is_insufficient else "ok")

        emb_model = getattr(self.retriever.backend, "model", None)
        emb_dim = (
            int(self.retriever.doc_matrix.shape[1])
            if self.retriever.doc_matrix is not None and len(self.retriever.doc_matrix.shape) == 2
            else None
        )
        return {
            "status": status,
            "question": q_clean,
            "llm_provider": getattr(self.llm_client, "provider_name", "custom"),
            "llm_model": getattr(self.llm_client, "model_name", "custom"),
            "retrieval_backend": self.retriever.backend.backend_name,
            "retrieval_mode": self.retriever.backend.retrieval_mode,
            "embedding_model": emb_model,
            "embedding_dim": emb_dim,
            "retriever_reused_from_disk": bool(getattr(self.retriever, "reused_from_disk", False)),
            "retrieval_fallback_reason": getattr(self.retriever, "fallback_reason", None),
            "iterations_used": iterations_used,
            "max_iterations": self.max_iterations,
            "iteration_limit_reached": iteration_limit_reached,
            "insufficient_evidence": is_insufficient,
            "answer": final_text,
            "retrieved_evidence": retrieved_evidence,
            "tool_computed_results": tool_computed_results,
            "citations": citations,
            "citation_validation": cit_val,
            "numerical_validation": num_val,
            "tool_calls_log": tool_calls_log,
        }


# ---------------------------------------------------------------------------
# CLI Entrypoint (Supports Single Query or 4 Required Audit Scenarios)
# ---------------------------------------------------------------------------

DEMO_SCENARIOS: List[Dict[str, str]] = [
    {
        "id": "small_boxes",
        "question": "Which images have suspiciously small cat bounding boxes (relative area <= 5%), and what are their exact areas and splits?",
    },
    {
        "id": "split_health_leakage",
        "question": "Check the overall dataset split health, class balance, and whether there is any exact or near-duplicate cross-split leakage.",
    },
    {
        "id": "model_performance",
        "question": "Compare V1 (primary) and V2 (experimental) validation and held-out test performance including AP50, AP75, mAP, and F1.",
    },
    {
        "id": "false_positives",
        "question": "Break down V1 validation false positives and V2 test false positives into background negative-image errors, poorly localized boxes, and duplicates.",
    },
]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Augle Agentic RAG Data Auditor (Task 7C).")
    parser.add_argument("--question", type=str, default=None, help="Single natural-language question.")
    parser.add_argument("--demo", action="store_true", help="Run the 4 demonstration audit scenarios.")
    parser.add_argument("--model", type=str, default=None, help="LLM model name override.")
    parser.add_argument("--offline-tfidf", action="store_true", help="Force offline TF-IDF sparse retrieval.")
    args = parser.parse_args(argv)

    auditor = AugleDataAuditor(
        llm_client=build_llm_client(model=args.model),
        use_gemini_embeddings=(False if args.offline_tfidf else None),
    )

    if args.demo:
        out = [auditor.ask(s["question"]) for s in DEMO_SCENARIOS]
        print(json.dumps(out, indent=2))
        return 0

    if not args.question:
        parser.error("Provide --question '...' or --demo.")
    res = auditor.ask(args.question)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
