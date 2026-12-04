# Augle — Cat Object Detection Pipeline & Agentic RAG Data Auditor

An end-to-end computer vision, from-scratch deep learning, and agentic Retrieval-Augmented Generation (RAG) auditing system built for the Augle AI/ML Engineering assignment.

---

## 1. Project Overview & Assignment Objective

The assignment spans three integrated engineering phases on a single-class domestic cat (`cat`, `category_id = 0`) detection task:

1. **Phase 1 — Data Engineering (`collect_and_annotate.py`, `dataset.py`)**: Automated image collection with provenance/licensing tracking (`Wikimedia Commons` & `Openverse`, plus optional Playwright headless Chromium), perceptual deduplication, zero-shot bounding-box proposals via Grounding DINO, human visual verification into valid COCO JSON, OpenCV preprocessing & geometry-consistent augmentations, and zero-leakage stratified splitting.
2. **Phase 2 — Deep Learning (`model.py`, `loss.py`, `train.py`, `inference.py`, `evaluate.py`)**: A custom PyTorch `Dataset` / `DataLoader` and a custom anchor-free CenterNet-style CNN (`CustomCatCenterNet`, `3,721,893` parameters) trained **from scratch on CPU** (no pretrained ResNet or off-the-shelf YOLO backbones), using a manual training loop, custom multi-component loss, cosine LR schedule, early stopping, TensorBoard logging, checkpoints, and reproducible evaluation — plus an isolated experimental V2 comparison (`CustomCatNetV2`, `1,641,174` parameters).
3. **Phase 3 — Agentic RAG & Evaluation Auditor (`rag_retriever.py`, `audit_tools.py`, `llm_auditor.py`, `app.py`)**: Structured ingestion of COCO annotations, split manifests, training histories, and evaluation reports into a persistent vector index (`results/rag_index/` and `results/rag_index_tfidf/`) with Gemini embeddings (`gemini-embedding-2`) and TF-IDF sparse fallback, bounded Gemini function calling (`gemini-3.5-flash-lite`) over seven deterministic Python audit tools + RAG retrieval, citation/numerical claim validation, and a decoupled Streamlit dashboard (`app.py`).

---

## 2. System Architecture & Pipeline

```mermaid
flowchart TD
    subgraph P1["Phase 1: Data Engineering & Annotation"]
        S["Wikimedia Commons + Openverse HTTP\n(Optional Playwright Chromium via --playwright)"] --> CA["collect_and_annotate.py\nSHA-256 + pHash/dHash + Quality Checks"]
        CA --> GD["Grounding DINO Proposals\nIDEA-Research/grounding-dino-tiny"]
        GD --> PROP["annotations/proposals.json\n(173 raw proposals, isolated)"]
        PROP --> REV["annotation_review.html\nHuman Verification -> annotations.json"]
        REV --> SPL["Stratified Cluster Splits\ntrain (126) / val (28) / test (26)"]
    end

    subgraph P2["Phase 2: From-Scratch CNN Detection"]
        SPL --> DS["dataset.py\nCatDetectionDataset + OpenCV Letterbox & Augment"]
        DS --> TR["train.py\nCustomCatCenterNet V1 (3.72M)\nAdamW + CosineAnnealingLR + TensorBoard"]
        TR --> INF["inference.py & evaluate.py\nCOCO 101-pt AP + Negative FP Analysis"]
        DS -. "Isolated Comparison" .-> TR2["train_v2.py + evaluate_v2.py\nCustomCatNetV2 Experimental (1.64M)"]
    end

    subgraph P3["Phase 3: Agentic RAG Data Auditor"]
        REV --> IDX["rag_retriever.py\n345 Evidence Chunks"]
        INF --> IDX
        TR --> IDX
        IDX --> VEC["Persistent Vector Store\nresults/rag_index/ & results/rag_index_tfidf/"]
        TOOLS["audit_tools.py\n7 Deterministic JSON Tools"] --> LLM["llm_auditor.py\nAugleDataAuditor (gemini-3.5-flash-lite)\nMax 5 Tool Iterations + Grounding Checks"]
        VEC --> LLM
        LLM --> UI["app.py (Decoupled Streamlit UI)"]
    end
```

---

## 3. Repository Structure & Deliverables

### Mandatory Assignment Deliverables

| File | Role |
| :--- | :--- |
| [`collect_and_annotate.py`](collect_and_annotate.py) | Image collector, Grounding DINO proposal generator, HTML reviewer, COCO validator, collision analyzer, and zero-leakage cluster splitter |
| [`dataset.py`](dataset.py) | Custom PyTorch `CatDetectionDataset`, OpenCV letterbox & affine/crop/flip box transforms, `TrainingAugmenter`, training-only normalization stats, `seed_worker`, `detection_collate_fn` |
| [`train.py`](train.py) | V1 manual training/validation loop, `AdamW`, `CosineAnnealingLR`, early stopping, full RNG/checkpoint resume, TensorBoard `SummaryWriter`, CSV/plots |
| [`llm_auditor.py`](llm_auditor.py) | `AugleDataAuditor` agentic RAG + Gemini function-calling orchestrator, tool argument validation, citation/numerical claim validation, and CLI (`--question`, `--demo`, `--offline-tfidf`) |
| [`requirements.txt`](requirements.txt) | Exact version pins matching the verified Python `3.12.4` Windows Anaconda environment |
| [`README.md`](README.md) | Complete project documentation, verified metrics, commands, and limitations |

### Supporting Components

| Component / Directory | Role |
| :--- | :--- |
| [`model.py`](model.py), [`loss.py`](loss.py) | Primary V1 detector (`CustomCatCenterNet`, `3,721,893` params) and anchor-free loss (`CatDetectionLoss`) |
| [`inference.py`](inference.py), [`evaluate.py`](evaluate.py) | V1 decoding, NMS, unletterboxing, CPU evaluation, COCO 101-pt AP, confusion matrix & negative-image FP analysis |
| [`model_v2.py`](model_v2.py), [`loss_v2.py`](loss_v2.py), [`train_v2.py`](train_v2.py), [`evaluate_v2.py`](evaluate_v2.py) | Isolated experimental V2 architecture (`CustomCatNetV2`, `1,641,174` params) kept strictly separate per [`docs/MODEL_SELECTION.md`](docs/MODEL_SELECTION.md) |
| [`audit_tools.py`](audit_tools.py) | Seven deterministic, strictly JSON-serializable Python audit functions |
| [`rag_retriever.py`](rag_retriever.py) | 345-chunk semantic corpus builder, `GeminiEmbeddingBackend`, `TfidfLexicalBackend`, and persistent disk loader/builder |
| [`app.py`](app.py) | Decoupled 4-tab Streamlit UI importing `llm_auditor` and `audit_tools` |
| [`config/`](config/) | `default_config.yaml`, `model_config.json`, `model_config_v2.json`, `preprocessing_config.json` |
| [`docs/`](docs/) | [`STAGE1_DESIGN.md`](docs/STAGE1_DESIGN.md), [`MODEL_SELECTION.md`](docs/MODEL_SELECTION.md) |
| [`annotations/`](annotations/), [`data/`](data/) | Verified COCO `annotations.json`, isolated `proposals.json`, `sources.csv`, raw images, `splits/{train,val,test,splits}.json` |
| [`results/`](results/), [`results_v2/`](results_v2/) | Checkpoints, TensorBoard event files, training CSVs, plots, validation/test reports, V1 vs V2 comparison reports, `rag_index/`, `rag_index_tfidf/` |
| [`tests/`](tests/), [`pytest.ini`](pytest.ini) | Unit & integration test suite and `pythonpath = .` configuration |
| [`.gitignore`](.gitignore), [`.env.example`](.env.example) | Repository hygiene rules and secret-free environment variable template |

---

## 4. Phase 1 — Data Collection, Annotation & Splits (`collect_and_annotate.py`)

### Data Collection & Provenance
- **Sources:** `Wikimedia Commons` (`174` valid images) and `Openverse` (`6` valid images), recorded across `318` total rows (`180` valid, `138` rejected/excluded) in [`data/sources.csv`](data/sources.csv).
- **Playwright & Robots Support:** `download_image_bytes(..., use_playwright=...)` implements headless Chromium downloads via `playwright.sync_api` (`--playwright` CLI flag), while `RobotsPolicyChecker` caches domain `robots.txt` policies. The persisted `180`-image dataset in `data/sources.csv` was collected via the Wikimedia Commons and Openverse HTTP endpoints.
- **Licensing & Source URLs:** Every valid image row in `data/sources.csv` includes non-empty `source_url`, `page_url`, `author`, `license`, `file_sha256`, `pixel_sha256`, `phash`, and `dhash` (`0` missing URLs, `0` missing licenses). Licenses span `CC BY-SA 4.0` (90), `CC BY-SA 3.0` (20), `CC BY-SA 2.0` (18), `CC0` (16), `CC BY 2.0` (11), `CC BY 4.0` (7), `Public domain` (7), `CC BY 3.0` (3), `by 2.0` (3), `by-nc 2.0` (2, academic non-commercial use), `CC BY-SA 3.0 de` (1), `by-sa 2.0` (1), and `CC BY 3.0 de` (1).
- **Deduplication:** Exact pixel SHA-256 deduplication plus perceptual `pHash` / `dHash` (Hamming threshold `<= 6`) union-find clustering yields `180` singleton clusters (`0` exact or near-duplicate pairs).

### Annotation Methodology & COCO Format
1. **Zero-Shot Proposals:** `collect_and_annotate.py propose` runs `IDEA-Research/grounding-dino-tiny` (`box_threshold=0.30`, `text_threshold=0.25`) and writes raw proposals strictly to [`annotations/proposals.json`](annotations/proposals.json) (`180` images, `173` proposed boxes, `status="proposed"`).
2. **Human Verification:** Reviewed via the HTML5 Canvas tool (`review-html` -> `results/reports/annotation_review.html`) and saved to [`annotations/annotations.json`](annotations/annotations.json): `144` `verified`, `6` `manual_corrected`, and `30` `verified_negative`.
3. **COCO Schema (`annotations/annotations.json`):** Standard COCO object structure (`info`, `licenses`, `categories`, `images`, `annotations`):
   ```json
   {
     "categories": [{"id": 0, "name": "cat", "supercategory": "animal"}],
     "images": [{"id": 1, "file_name": "data/images/positive/single_cat/img_00001.jpg", "width": 4032, "height": 3024, "category_tag": "single_cat", "annotation_status": "verified"}],
     "annotations": [{"id": 1, "image_id": 1, "category_id": 0, "category_name": "cat", "bbox": [x, y, w, h], "area": w*h, "iscrowd": 0}]
   }
   ```
4. **Validation (`results/reports/annotation_quality_report.json` & `dataset_summary.json`):** `invalid_boxes_count = 0`, `unreadable_images = []`, `dimension_mismatches = []`, `is_clean = true`.

### Verified Dataset Statistics & Zero-Leakage Splits
- **Total Verified Images:** `180` (`150` positive `single_cat` with `1` box each; `30` `negative` background images; `0` multi-cat images; negative-to-positive ratio `0.20`).
- **Negative Subcategories:** `car_vehicle` (`5`), `dog` (`5`), `fox` (`5`), `person` (`5`), `plush_toy` (`4`), `room_furniture` (`4`), `other_animal_object` (`2`).
- **Image Resolutions:** Width `329`–`6240` px (median `2802`), height `332`–`6000` px (median `2295`), all `>= 320x320`.
- **Bounding-Box Coverage (`results/reports/dataset_audit_report.json`):** Relative box area ranges from `1.1949%` to `99.9693%` (`median = 50.6804%`, `mean = 51.3506%`, `q25 = 29.2410%`, `q75 = 74.7765%`); `5` small boxes `<= 5%` (`image_id` `251`, `54`, `194`, `196`, `212`), `19` large boxes `>= 85%`; aspect ratio (`w/h`) `0.3029`–`2.6594` (median `1.0764`).

| Split | File | Total Images | Positive (`single_cat`) | Negative | Total GT Boxes | Share of Total |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | [`data/splits/train.json`](data/splits/train.json) | 126 | 105 | 21 | 105 | 70.00% |
| **Validation** | [`data/splits/val.json`](data/splits/val.json) | 28 | 23 | 5 | 23 | 15.56% |
| **Test (Held-Out)** | [`data/splits/test.json`](data/splits/test.json) | 26 | 22 | 4 | 22 | 14.44% |

- **Leakage Verification (`data/splits/splits.json`, `results/reports/dataset_audit_report.json`):** `zero_leakage_verified = true`, `exact_cross_split_dups = []`, `near_le6_cross_split_dups = []`, `near_le10_pairs = []`.

---

## 5. Preprocessing & Augmentation (`dataset.py`)

`CatDetectionDataset` loads EXIF-corrected RGB images and applies deterministic geometry transformations (`detection_collate_fn` batches variable-length box lists alongside `[B, 3, 256, 256]` tensors):

- **Letterbox Resizing (`letterbox_image_and_boxes`)**: Aspect-ratio-preserving OpenCV resize (`cv2.INTER_AREA` downsampling, `cv2.INTER_LINEAR` upsampling) padded with neutral gray `pad_value = 114` to `256x256`, transforming normalized `[cx, cy, w, h]` boxes consistently.
- **Training Augmentations (`TrainingAugmenter`)**:
  - Horizontal flip (`prob = 0.5`)
  - Combined affine rotation (`±10.0°`), scale (`0.85–1.15`), and translation (`±8%`) via `cv2.getRotationMatrix2D` + `cv2.warpAffine` (`BORDER_CONSTANT`, `(114, 114, 114)`), projecting all 4 box corners, taking tight axis-aligned bounds, clipping, and filtering by visibility
  - Random crop (`prob = 0.35`, `cv2.resize`, `min_box_visibility = 0.40`)
  - Brightness & contrast jitter (`±0.2`)
- **Training-Only Normalization (`config/preprocessing_config.json`)**: Computed strictly over the `126` training images (`mean = [0.461559, 0.444807, 0.404412]`, `std = [0.221158, 0.216107, 0.218396]`).
- **Reverse Mapping (`unletterbox_xyxy_px`)**: Maps `256x256` predicted boxes back to original image pixel coordinates.

---

## 6. Phase 2 — Custom CNN Architecture, Loss & Training (`model.py`, `loss.py`, `train.py`)

### Primary Architecture & Design Justification: `CustomCatCenterNet` (V1)
- **Zero Pretrained Weights:** Built purely from `nn.Conv2d`, `nn.BatchNorm2d`, `nn.SiLU`, and residual blocks (`kaiming_normal_` initialization, `-2.19` heatmap bias prior) — no `torchvision.models`, ResNet, or YOLO weights.
- **Parameter Breakdown (`results/reports/model_summary.txt`):** `3,721,893` total parameters (`encoder = 2,981,600`, `decoder = 628,992`, `head = 111,301`).
- **Encoder–Decoder & Anchor-Free Head:**
  - **Encoder:** Stem (`256→128`, `32` ch) + 4 residual downsampling stages (`64→32→16→8` px with `[64, 128, 192, 256]` channels), capturing both fine edges and global `8x8` context for large cats (up to `99.97%` image area) and background rejection.
  - **FPN Decoder:** Top-down bilinear upsampling with `1x1` lateral skip connections (`[128, 96, 64]`) to a stride-4 `64x64` feature map (configurable `output_stride = 2` supported).
  - **3 Dense Heads (`head_hidden_channels = 64`):**
    1. `heatmap` `[B, 1, 64, 64]`: raw center logits (`sigmoid` probability)
    2. `wh` `[B, 2, 64, 64]`: `sigmoid` normalized width/height in `(0, 1)`
    3. `offset` `[B, 2, 64, 64]`: `0.5 + 1.6 * tanh(raw)` spanning `(-1.1, 2.1)` to support `neighbor_fallback` center assignment without overwriting targets.

### Custom Loss, Scheduler & Training Methodology
- **Loss (`CatDetectionLoss` in `loss.py`):**
  $$L_{\text{total}} = 1.0\,L_{\text{heatmap}} + 5.0\,L_{\text{wh}} + 1.0\,L_{\text{offset}} + 1.0\,L_{\text{CIoU}}$$
  where $L_{\text{heatmap}}$ is penalty-reduced focal loss ($\alpha = 2.0, \beta = 4.0$) over adaptive 2D Gaussian targets, $L_{\text{wh}}$ and $L_{\text{offset}}$ are Smooth L1 losses ($\beta = 0.05$) at sparse positive indices only, and $L_{\text{CIoU}}$ is Complete IoU loss.
- **Manual Training Loop (`train.py`):** Explicit `train_one_epoch` / `validate_one_epoch` loops with `AdamW` (`lr = 0.001`, `weight_decay = 1e-4`), `CosineAnnealingLR` (`T_max = 50`, `eta_min = 1e-5`), gradient clipping (`10.0`), non-finite gradient/parameter assertions, early stopping (`patience = 18`), and full checkpointing (`model`, `optimizer`, `scheduler`, `Python/NumPy/Torch` RNGs, `DataLoader` generator, `TrainingAugmenter` RNG state).
- **TensorBoard & Artifacts Verified on Disk:**
  - `results/logs/events.out.tfevents.1796326714.aa8f982657a2.6382.0` contains `50` logged scalar steps for `train/*` & `val/*` losses, `train/lr`, `train/epoch_seconds`, `train/assigned_instances`, `train/collisions`, and `1` logged `train/augmented_samples` image grid.
  - Training curves and preprocessing visualizations are saved under `results/plots/` (`loss_curves.png`, `component_loss_curves.png`, `learning_rate_curve.png`, `epoch_time.png`, `stage3_augmentation_before_after.png`, `stage3_bbox_transforms.png`, `stage3_pos_neg_preprocessing.png`, `stage4_architecture_diagram.png`).
  - Checkpoints saved under `results/checkpoints/` (`best_model.pth`, `last_checkpoint.pth`, `checkpoint_epoch_010`–`050.pth`). *(Note: `trained_model_package/` is currently an empty placeholder directory.)*

### Training Results (`results/reports/training_history.csv` & `results_v2/reports/training_history.csv`)

| Model | Epochs Completed | Best Epoch | Epoch 1 (Train / Val Loss) | Best Val Loss (Train / Val) | Final Epoch (Train / Val Loss) | Final LR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V1 (`CustomCatCenterNet`, Primary)** | 50 | **32** | 20.0246 / 813.6219 | 3.3789 / **3.5627** | 3.0139 / 3.8953 | 0.000521 |
| **V2 (`CustomCatNetV2`, Experimental)** | 33 (early stopped) | **15** | 9.0008 / 7.4272 | 5.8892 / **6.1651** | 4.8162 / 6.9264 | 0.000453 |

*(Note: V2 `val_total_loss` includes auxiliary `val_quality_loss` terms and is not directly comparable in raw loss magnitude to V1.)*

### Experimental Comparison (`CustomCatNetV2`)
Kept strictly isolated in [`model_v2.py`](model_v2.py), [`loss_v2.py`](loss_v2.py), [`train_v2.py`](train_v2.py), and [`evaluate_v2.py`](evaluate_v2.py) (`1,641,174` params, GroupNorm encoder, BiFPN fusion, `1.1 * sigmoid` box head, 3×3 core supervision, and quality head scoring `sqrt(sigmoid(heatmap) * sigmoid(quality))`). Per [`docs/MODEL_SELECTION.md`](docs/MODEL_SELECTION.md), **V1 remains the selected primary model**.

---

## 7. Evaluation Metrics & V1/V2 Comparison (`evaluate.py`)

> **Small-Sample Statistical Caveat:** Validation has `28` images (`23` positive, `5` negative) and held-out test has `26` images (`22` positive, `4` negative). A single image shifts Recall/F1 by `~4.3–4.5%` and negative FP rate by `20–25%`.

Shared evaluation settings: `iou_threshold = 0.50`, `nms_iou_threshold = 0.45`, `top_k = 100`, `max_detections = 30`, `pr_confidence_threshold = 0.05`, COCO 101-point interpolated AP. Validation-selected operating thresholds were frozen before test evaluation (**V1: `0.12`**, **V2: `0.14`**).

### Validation Split (`28` images: `23` pos, `5` neg)

| Metric | V1 @ `0.12` (Primary) | V2 @ `0.14` (Experimental) | Source |
| :--- | :---: | :---: | :--- |
| **Checkpoint Epoch** | 32 | 15 | [`results/comparison/v1_vs_v2_validation_comparison.md`](results/comparison/v1_vs_v2_validation_comparison.md) |
| **TP / FP / FN** | **14 / 13 / 9** | 13 / 15 / 10 | [`results/reports/validation/evaluation_summary.json`](results/reports/validation/evaluation_summary.json) |
| **Precision / Recall / F1** | **0.5185 / 0.6087 / 0.5600** | 0.4643 / 0.5652 / 0.5098 | Validation sweep |
| **AP@0.50** | 0.3496 | **0.3636** | PR curve (`conf >= 0.05`) |
| **AP@0.75** | 0.0348 | **0.1074** | PR curve (`conf >= 0.05`) |
| **mAP@0.50:0.95** | 0.1089 | **0.1608** | COCO 10-IoU average |
| **Mean Matched IoU** | 0.6752 | **0.7068** | Matched TPs |
| **Neg Images w/ FP (of 5)** | **3 (`60%`, 3 FPs)** | 5 (`100%`, 5 FPs) | Negative-image analysis |
| **Pure CPU Forward (ms)** | **33.555 ms** | 47.425 ms | `[1, 3, 256, 256]` CPU |

### Held-Out Test Split (`26` images: `22` pos, `4` neg)

| Metric | V1 Primary (`conf >= 0.12`) | V2 Experimental (`conf >= 0.14`) | Source |
| :--- | :---: | :---: | :--- |
| **TP / FP / FN** | **16 / 11 / 6** | **16 / 11 / 6** | [`results/comparison/v1_vs_v2_test_comparison.md`](results/comparison/v1_vs_v2_test_comparison.md) |
| **Precision / Recall / F1** | **0.5926 / 0.7273 / 0.6531** | 0.5926 / 0.7273 / 0.6531 | [`results/reports/test/evaluation_summary.json`](results/reports/test/evaluation_summary.json) |
| **Single-Cat P / R / F1** | **0.7273 / 0.7273 / 0.7273** (FP=6) | 0.6957 / 0.7273 / 0.7111 (FP=7) | Positive subset |
| **AP@0.50** | **0.5728** | 0.5349 | PR curve (`conf >= 0.05`) |
| **AP@0.75** | **0.0964** | 0.0260 | PR curve (`conf >= 0.05`) |
| **mAP@0.50:0.95** | **0.2288** | 0.1695 | COCO 10-IoU average |
| **Mean Matched IoU** | **0.7261** | 0.6825 | Matched TPs |
| **Neg-Image FP / Rate (of 4)** | 5 FPs / `100%` (4/4) | **4 FPs** / `100%` (4/4) | Both struggle on negatives |
| **Duplicate Detections** | `0` | `0` | `nms_iou = 0.45` |
| **Parameters** | `3,721,893` | **`1,641,174`** (`-55.9%`) | Model configs |
| **Pure CPU Forward (ms)** | **33.680 ms** (med `33.533 ms`) | 47.634 ms (med `47.364 ms`) | `v1_vs_v2_test_summary.json` |
| **Mean E2E CPU Latency / Image** | 173.736 ms | **165.358 ms** | Full image load + decode |

---

## 8. Phase 3 — RAG, LLM Function Calling & Streamlit Dashboard

### RAG Architecture & Dense vs. Sparse Retrieval (`rag_retriever.py`)
- **Corpus (`345` semantic chunks):** Built deterministically by `build_rag_corpus()` from `annotations/annotations.json` (`180` image records + `6` small-box findings), `data/splits/*.json` (`3`), `results/reports/*.json` (`3`), V1 & V2 `training_history.csv` (`12`), configs & `docs/MODEL_SELECTION.md` (`6`), V1 & V2 evaluation summaries/sweeps/errors/per-image predictions (`123`), and comparison reports (`12`). Corpus SHA-256 signature: `d166584c...`.
- **Two Pluggable Backends:**
  1. **Dense Semantic (`GeminiEmbeddingBackend`, `retrieval_mode="dense_semantic"`):** Uses `google.genai` `gemini-embedding-2` (`3072`-dim L2-normalized dense cosine similarity) with batch size `16` and exponential backoff (`max_retries=5`) on HTTP `429`/`503`.
  2. **Sparse Lexical (`TfidfLexicalBackend`, `retrieval_mode="sparse_lexical"`):** Offline `scikit-learn` L2-normalized TF-IDF (`ngram_range=(1, 2)`, `11,243` features) cosine similarity.
- **Current Persisted Index State on Disk:**
  - `results/rag_index/` contains `dense_vectors.npz` (`(345, 3072)` `float32`, finite, unit L2 norms verified offline) alongside `chunks.json` (`345` chunks), `vectors.npz`, `backend_state.json`, and `manifest.json`. Currently, `results/rag_index/manifest.json` and `backend_state.json` point to `tfidf_lexical` (`vectors.npz`), so in Auto mode `load_or_build()` sees a backend mismatch against `GeminiEmbeddingBackend`, attempts to re-embed via Gemini API, and falls back in memory to `TfidfLexicalBackend` (`fallback_to_tfidf=True`) during the current Gemini embedding `429 RESOURCE_EXHAUSTED` quota outage.
  - `results/rag_index_tfidf/` holds a ready-to-use persisted `tfidf_lexical` index (`reused_from_disk=True`).

### LLM Function Calling & Deterministic Audit Tools (`audit_tools.py`, `llm_auditor.py`)
`AugleDataAuditor` connects `GeminiLLMClient` (`gemini-3.5-flash-lite`, `temperature=0.0`, `max_iterations=5`) with **8 registered tools** (7 deterministic Python tools in `audit_tools.py` + `retrieve_evidence` in `rag_retriever.py`), validating unknown tools, disallowed/missing arguments, citations (`validate_citations`), and numeric literals (`validate_numerical_claims`):

1. `retrieve_evidence` — Metadata-filtered (`model_version`, `split`, `source_type`, `image_id`) top-k vector lookup over the 345 RAG chunks.
2. `dataset_stats` — Exact image counts, pos/neg balance, class distribution, split breakdown, and malformed record checks.
3. `find_small_boxes` — Computes COCO pixel & relative areas and flags boxes `<= max_rel_area`.
4. `training_summary` — Reads V1 or V2 `training_history.csv` for epoch counts, best/final losses, and unavailable metrics.
5. `get_eval_metrics` — Reads saved V1 or V2 `evaluation_summary.json` metrics (`validation` or `test`) strictly separately.
6. `check_split_leakage` — Verifies exact SHA-256 and perceptual pHash/dHash cross-split duplicates and manifest ID/cluster disjointness.
7. `categorize_false_positives` — Categorizes FPs in `detection_errors.json` into negative-image background FPs, poorly localized positive FPs, and duplicates.
8. `analyze_detections` — Returns ground truth, saved predictions, matched IoUs, and FP/FN details for a given `image_id`.

### Decoupled Streamlit Dashboard (`app.py`)
[`app.py`](app.py) is strictly separate from [`llm_auditor.py`](llm_auditor.py) and provides 4 tabs:
1. **AI Data Auditor** — 5 suggested prompt buttons, custom query form, session `query_history`, tool-call JSON expanders, retrieved RAG evidence, citation/numerical grounding metrics, and graceful error alerts.
2. **Dataset & Leakage Overview** — Live metrics from `dataset_stats`, `check_split_leakage`, and `find_small_boxes`.
3. **V1 vs V2 Model Comparison** — Side-by-side validation & test tables, training history summaries, and saved PR/IoU comparison charts.
4. **RAG & Vector Store Status** — Active retrieval backend (`dense_semantic` vs `sparse_lexical`), vector dimensions, `results/rag_index/manifest.json`, and corpus chunk breakdown.
- **Sidebar Controls:** Toggle between `Auto (Gemini Dense -> TF-IDF Fallback)` and `Offline TF-IDF Only (sparse_lexical)` (note: offline retrieval avoids Gemini *embedding* calls; live natural-language synthesis still uses `GeminiLLMClient` unless mocked).

---

## 9. Installation & Environment Configuration

### Tested Environment
- **OS:** Windows
- **Python:** `3.12.4` (Anaconda)
- **Compute:** CPU-only (`torch==2.8.0+cpu`, `torchvision==0.23.0+cpu`)

### Installation

```powershell
conda create -n augle python=3.12.4 -y
conda activate augle

# Install pinned dependencies (using PyTorch CPU wheel index on CPU-only machines)
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Install Playwright Chromium binary (required only for collect_and_annotate.py collect --playwright)
playwright install chromium
```

> **Environment Pinning Note:** `requirements.txt` pins exact package versions verified in the active Anaconda Python `3.12.4` environment. A clean installation into an empty virtualenv has **not** been executed; `pip check` in the active Anaconda environment reports metadata constraint warnings (`opencv-python 4.12.0.88` declaring `numpy>=2` alongside `numpy==1.26.4`, and `streamlit 1.32.0` metadata caps on `pillow<11`, `pandas<3`, `packaging<24`, `protobuf<5`, `rich<14`, `tenacity<9`), though all modules and tests run successfully in this environment.

### Environment Variables (Never Commit Secrets)
Copy [`.env.example`](.env.example) or set session variables in PowerShell:

```powershell
$env:GEMINI_API_KEY = "your-gemini-api-key"
$env:AUDITOR_LLM_MODEL = "gemini-3.5-flash-lite"
$env:GEMINI_EMBEDDING_MODEL = "gemini-embedding-2"
```

---

## 10. Exact Execution & Reproducibility Commands

```powershell
# Phase 1: Data collection, proposals, validation, collisions, splits
python collect_and_annotate.py collect                  # or add --playwright
python collect_and_annotate.py propose
python collect_and_annotate.py review-html
python collect_and_annotate.py validate
python collect_and_annotate.py collisions
python collect_and_annotate.py split

# Phase 2: Train V1 from scratch (deterministic seed=42 from config/default_config.yaml), evaluate, infer
python train.py --config config/default_config.yaml --device cpu --epochs 50 --no-amp
python evaluate.py --checkpoint results/checkpoints/best_model.pth --split val --confidence-threshold 0.12 --device cpu
python evaluate.py --checkpoint results/checkpoints/best_model.pth --split test --confidence-threshold 0.12 --device cpu
python inference.py --checkpoint results/checkpoints/best_model.pth --image data/images/positive/single_cat/img_00018.jpg --confidence-threshold 0.12 --output out_pred.png

# Inspect TensorBoard logs
tensorboard --logdir results/logs

# Phase 3: Agentic RAG Auditor CLI & Streamlit Dashboard
python llm_auditor.py --offline-tfidf --question "Check overall dataset split health"
python llm_auditor.py --demo --offline-tfidf
streamlit run app.py
```

**Reproducibility Notes:** `train.py` seeds Python, NumPy, and PyTorch (`seed=42`), isolates per-worker RNGs via `seed_worker`, stores `config/preprocessing_config.json` from training split only, saves full RNG/scheduler/augmenter states in checkpoints, and keeps validation threshold selection (`0.12`) strictly frozen before test evaluation.

---

## 11. Automated Tests (`pytest`)

`pytest.ini` configures `pythonpath = .` and `testpaths = tests`. Run the full CPU test suite with:

```powershell
pytest tests/ -v --tb=short
```

Latest verified test run (`Python 3.12.4`, CPU-only `torch==2.8.0+cpu`, `125.84s`):
- **99 passed, 1 skipped** (`tests/test_model_v2.py::test_cuda_fp16_autocast_when_available` skipped cleanly because CUDA is not available on this CPU-only machine).

---

## 12. Genuine End-to-End Logged Demo Outputs

### A. Saved On-Disk JSON Transcript ([`out.json`](out.json)) — Offline TF-IDF + Live Gemini LLM
Verified directly in `out.json` (`llm_provider = "gemini"`, `llm_model = "gemini-3.5-flash-lite"`, `retrieval_backend = "tfidf_lexical"`, `retrieval_mode = "sparse_lexical"`, `retriever_reused_from_disk = true`, `iterations_used = 2`, `status = "ok"`):
- **Question:** `"Check overall dataset split health"`
- **Python & RAG Tools Invoked:**
  1. `check_split_leakage({})` -> `zero_leakage_verified = true`, `splits_manifest_counts = {"train": 126, "val": 28, "test": 26}`
  2. `dataset_stats({})` -> `total_images = 180`, `positive_images = 150`, `negative_images = 30`, `malformed_annotations_count = 0`
  3. `retrieve_evidence({"query": "split manifesto train validation test audit"})` -> top-5 chunks (`annotation_quality_and_collision_limitations`, `dataset_audit_leakage_and_boxes`, `comparison_validation_sec_1`, `comparison_test_sec_5`, `small_boxes_summary_le_5pct`)
- **Verification:** `all_citations_valid = true`, `numerical_validation = 24 / 24` (`all_numbers_grounded = true`).

### B. Prior Live Gemini Dense Execution Logs (Captured Before Embedding Quota Outage)
Captured in an earlier live run of `AugleDataAuditor` (`gemini-3.5-flash-lite` + persisted `gemini-embedding-2` `3072`-dim dense index):
- **Scenario 1 (`small_boxes`):** `tools = ["find_small_boxes"]`, `iterations_used = 3`, `all_citations_valid = True`, `numerical_validation = 70/70 grounded (True)` — identified the `5` boxes `<= 5%` (`img_00251` `1.19%`, `img_00054` `1.23%`, `img_00194` `1.40%`, `img_00196` `2.69%`, `img_00212` `4.98%`).
- **Scenario 2 (`split_health_leakage`):** `tools = ["dataset_stats", "check_split_leakage"]`, `iterations_used = 3`, `all_citations_valid = True`, `numerical_validation = 31/33 grounded (False — flagged ungrounded tokens 0.231, 130)` — demonstrating the automated hallucination guardrail in action.

*(Note: Raw JSON transcripts for `find_small_boxes`, `get_eval_metrics`, and `categorize_false_positives` are not saved separately on disk; `out.json` currently captures `check_split_leakage`, `dataset_stats`, and `retrieve_evidence`.)*

---

## 13. Feature Verification Status & Known Limitations

### Feature Status Summary
- **Successfully Tested (Offline / Local):** All dataset validation & splitting logic, OpenCV geometry transforms & `TrainingAugmenter`, V1 & V2 model forward passes & checkpoint loading, loss & collision handling, COCO 101-pt evaluation, TensorBoard scalar & image event verification, TF-IDF retrieval on the 345-chunk index, all 7 `audit_tools` functions, `AugleDataAuditor` guardrails (mocked LLM), and Streamlit `AppTest` rendering/error handling (when offline TF-IDF is active).
- **Implemented, Not Independently Re-Executed End-to-End Here:** Full 50-epoch retraining, live `--playwright` image collection, fresh empty-virtualenv installation, and live `dense_semantic` query execution during the current quota outage.
- **Temporarily Unavailable External Service:** Gemini embedding requests (`gemini-embedding-2`) are currently blocked by free-tier daily quota (`429 RESOURCE_EXHAUSTED`). Auto mode in `app.py` / `llm_auditor.py` is affected by both the quota outage and `results/rag_index/manifest.json` currently pointing to `tfidf_lexical`, causing `load_or_build()` to retry embedding calls before falling back to TF-IDF in memory.

### Known Engineering Limitations
1. **Small Dataset & High Split Variance:** With `180` total images (`28` val, `26` test) and `0` multi-cat images, single-image changes shift metrics by `~4.3–4.5%`, and multi-cat center collision resolution is verified via unit tests rather than real multi-cat images.
2. **Negative-Image False Positives:** Both V1 and V2 produced at least one FP on `4/4` held-out negative test images (`100%` negative-image FP rate) at their frozen thresholds (`0.12` / `0.14`).
3. **TensorBoard vs. W&B:** `train.py` uses TensorBoard (`SummaryWriter`) plus CSV/Matplotlib outputs; `wandb` is intentionally not duplicated.
4. **Demo Video Not Included Yet:** The final walkthrough/demo video is not present in the repository and will be added manually prior to final submission.
