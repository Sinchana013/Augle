"""Stage 6: Manual PyTorch training pipeline for CustomCatCenterNet.

Implements:
- Manual training & validation loops with sample-weighted epoch loss aggregation
- Automatic CUDA detection with CPU fallback and optional CUDA AMP (GradScaler)
- AdamW/Adam optimizer, Cosine/ReduceLROnPlateau LR scheduler, gradient clipping
- Collision-safe target assignment (neighbor_fallback + overflow_policy='error')
- Complete checkpointing (model, optimizer, scheduler, scaler, Python/NumPy/Torch/CUDA RNGs,
  DataLoader generator state, configs, history) and horizon-safe resume support
- Early stopping on validation loss, TensorBoard logging, CSV history, and Matplotlib curves

Portable across Windows and Google Colab via pathlib.Path and relative paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset import (
    CatDetectionDataset,
    TrainingAugmenter,
    compute_training_normalization_stats,
    denormalize_image_tensor,
    detection_collate_fn,
    seed_worker,
)
from loss import CatDetectionLoss
from model import CustomCatCenterNet, ModelConfig

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default_config.yaml"
CHECKPOINT_VERSION = "1.2.0"


# ---------------------------------------------------------------------------
# Reproducibility & Device Helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    """Select CUDA GPU when requested/available, with safe CPU fallback."""
    req = requested.lower().strip()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("[warn] CUDA requested but unavailable; falling back to CPU.", flush=True)
        return torch.device("cpu")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{requested}'. Use 'auto', 'cuda', or 'cpu'.")


# ---------------------------------------------------------------------------
# Optimizer, Scheduler & Complete Checkpoint Utilities
# ---------------------------------------------------------------------------


def build_optimizer(
    model: torch.nn.Module,
    optimizer_name: str = "adamw",
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    name = optimizer_name.lower().strip()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Use 'adamw' or 'adam'.")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str = "cosine",
    epochs: int = 100,
    lr: float = 1e-3,
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    name = scheduler_name.lower().strip()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(epochs)), eta_min=max(1e-6, lr * 0.01)
        )
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
        )
    if name == "none":
        return None
    raise ValueError(f"Unsupported scheduler '{scheduler_name}'. Use 'cosine', 'plateau', or 'none'.")


def _normalize_size_pair(val: Any) -> Optional[List[int]]:
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        s = int(val)
        return [s, s]
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return [int(val[0]), int(val[1])]
    return None


def _float_close(a: float, b: float, tol: float = 1e-6) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=tol)


def _float_seq_close(a: Any, b: Any, tol: float = 1e-6) -> bool:
    if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)) or len(a) != len(b):
        return False
    return all(_float_close(float(x), float(y), tol=tol) for x, y in zip(a, b))


def validate_checkpoint_compatibility(
    ckpt: Dict[str, Any],
    model: CustomCatCenterNet,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    expected_optimizer_name: Optional[str] = None,
    expected_scheduler_name: Optional[str] = None,
    expected_scheduler_epochs: Optional[int] = None,
    expected_training_config: Optional[Dict[str, Any]] = None,
    expected_preprocessing_config: Optional[Dict[str, Any]] = None,
    expected_loss_config: Optional[Dict[str, Any]] = None,
    expected_seed: Optional[int] = None,
) -> None:
    """Validate checkpoint metadata against current configuration before loading state.

    Backward-compatible with older checkpoints when optional metadata keys are
    absent, while rejecting any present setting that conflicts with current config.
    """
    cur_mcfg = asdict(model.config)
    ckpt_mcfg = ckpt.get("model_config")
    if isinstance(ckpt_mcfg, dict):
        for key, ckpt_val in ckpt_mcfg.items():
            if key not in cur_mcfg or ckpt_val is None:
                continue
            cur_val = cur_mcfg[key]
            if key == "input_size":
                if _normalize_size_pair(ckpt_val) != _normalize_size_pair(cur_val):
                    raise ValueError(
                        f"Checkpoint input dimensions mismatch ('model_config.input_size'): "
                        f"checkpoint has {ckpt_val!r}, current has {cur_val!r}."
                    )
            elif key == "output_stride":
                if int(ckpt_val) != int(cur_val):
                    raise ValueError(
                        f"Checkpoint output_stride mismatch: checkpoint has {ckpt_val!r}, "
                        f"current has {cur_val!r}."
                    )
            elif ckpt_val != cur_val:
                raise ValueError(
                    f"Checkpoint model_config mismatch for '{key}': checkpoint has {ckpt_val!r}, "
                    f"current has {cur_val!r}."
                )

    if ckpt.get("class_mapping") is not None and ckpt["class_mapping"] != cur_mcfg.get("class_mapping"):
        raise ValueError(
            f"Checkpoint class_mapping mismatch: checkpoint has {ckpt['class_mapping']!r}, "
            f"current has {cur_mcfg.get('class_mapping')!r}."
        )

    # Validate preprocessing metadata (cross-checking input_size against model_config too)
    ckpt_prep = ckpt.get("preprocessing_config")
    if isinstance(ckpt_prep, dict):
        ckpt_prep_size = _normalize_size_pair(ckpt_prep.get("input_size"))
        if ckpt_prep_size is None and "input_width" in ckpt_prep:
            ckpt_prep_size = _normalize_size_pair(
                [ckpt_prep.get("input_height", ckpt_prep["input_width"]), ckpt_prep["input_width"]]
            )
        if ckpt_prep_size is not None and ckpt_prep_size != _normalize_size_pair(cur_mcfg.get("input_size")):
            raise ValueError(
                f"Checkpoint preprocessing input dimensions mismatch: checkpoint preprocessing "
                f"input_size={ckpt_prep_size!r}, current model input_size={cur_mcfg.get('input_size')!r}."
            )

        if isinstance(expected_preprocessing_config, dict):
            exp_prep_size = _normalize_size_pair(expected_preprocessing_config.get("input_size"))
            if exp_prep_size is None and "input_width" in expected_preprocessing_config:
                exp_prep_size = _normalize_size_pair(
                    [
                        expected_preprocessing_config.get("input_height", expected_preprocessing_config["input_width"]),
                        expected_preprocessing_config["input_width"],
                    ]
                )
            if ckpt_prep_size is not None and exp_prep_size is not None and ckpt_prep_size != exp_prep_size:
                raise ValueError(
                    f"Checkpoint preprocessing input_size mismatch: checkpoint has {ckpt_prep_size!r}, "
                    f"current has {exp_prep_size!r}."
                )
            if "mean" in ckpt_prep and "mean" in expected_preprocessing_config:
                if not _float_seq_close(ckpt_prep["mean"], expected_preprocessing_config["mean"], tol=1e-5):
                    raise ValueError(
                        f"Checkpoint preprocessing 'mean' mismatch: checkpoint has {ckpt_prep['mean']!r}, "
                        f"current has {expected_preprocessing_config['mean']!r}."
                    )
            if "std" in ckpt_prep and "std" in expected_preprocessing_config:
                if not _float_seq_close(ckpt_prep["std"], expected_preprocessing_config["std"], tol=1e-5):
                    raise ValueError(
                        f"Checkpoint preprocessing 'std' mismatch: checkpoint has {ckpt_prep['std']!r}, "
                        f"current has {expected_preprocessing_config['std']!r}."
                    )
            if "pad_value" in ckpt_prep and "pad_value" in expected_preprocessing_config:
                if int(ckpt_prep["pad_value"]) != int(expected_preprocessing_config["pad_value"]):
                    raise ValueError(
                        f"Checkpoint preprocessing 'pad_value' mismatch: checkpoint has {ckpt_prep['pad_value']!r}, "
                        f"current has {expected_preprocessing_config['pad_value']!r}."
                    )

    # Validate optimizer type
    ckpt_train = ckpt.get("training_config") if isinstance(ckpt.get("training_config"), dict) else {}
    ckpt_opt_name = ckpt.get("optimizer_name") or ckpt_train.get("optimizer")
    cur_opt_name = expected_optimizer_name or (optimizer.__class__.__name__.lower() if optimizer is not None else None)
    if ckpt_opt_name is not None and cur_opt_name is not None:
        if str(ckpt_opt_name).lower().strip() != str(cur_opt_name).lower().strip():
            raise ValueError(
                f"Optimizer mismatch on resume: checkpoint used '{ckpt_opt_name}', current has '{cur_opt_name}'."
            )

    # Validate scheduler type, cosine epoch horizon, and cosine eta_min
    ckpt_sched_name = ckpt.get("scheduler_name") or ckpt_train.get("scheduler")
    cur_sched_name = expected_scheduler_name
    if cur_sched_name is None and scheduler is not None:
        if isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
            cur_sched_name = "cosine"
        elif isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            cur_sched_name = "plateau"

    if ckpt_sched_name is not None and cur_sched_name is not None:
        if str(ckpt_sched_name).lower().strip() != str(cur_sched_name).lower().strip():
            raise ValueError(
                f"Scheduler mismatch on resume: checkpoint used '{ckpt_sched_name}', "
                f"requested '{cur_sched_name}'."
            )

    ckpt_sched_epochs = ckpt.get("scheduler_total_epochs")
    if ckpt_sched_epochs is None:
        ckpt_sched_epochs = ckpt_train.get("epochs")
    cur_sched_epochs = expected_scheduler_epochs
    if cur_sched_epochs is None and isinstance(expected_training_config, dict):
        cur_sched_epochs = expected_training_config.get("epochs")

    if (
        cur_sched_name is not None
        and str(cur_sched_name).lower().strip() == "cosine"
        and cur_sched_epochs is not None
        and ckpt_sched_epochs is not None
        and int(ckpt_sched_epochs) != int(cur_sched_epochs)
    ):
        raise ValueError(
            f"Cosine scheduler horizon mismatch on resume: checkpoint was created with "
            f"total_epochs={ckpt_sched_epochs}, but resume requested epochs={cur_sched_epochs}. "
            "Keep total epochs consistent when resuming a CosineAnnealingLR schedule."
        )

    ckpt_sched_sd = ckpt.get("scheduler_state_dict")
    if (
        isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        and isinstance(ckpt_sched_sd, dict)
        and "eta_min" in ckpt_sched_sd
        and not _float_close(ckpt_sched_sd["eta_min"], scheduler.eta_min, tol=1e-12)
    ):
        raise ValueError(
            f"Cosine scheduler eta_min mismatch on resume: checkpoint has {ckpt_sched_sd['eta_min']!r}, "
            f"current scheduler has {scheduler.eta_min!r}."
        )

    # Validate material training hyperparameters
    if isinstance(expected_training_config, dict) and ckpt_train:
        for fkey in ("learning_rate", "weight_decay", "grad_clip_norm"):
            if fkey in ckpt_train and fkey in expected_training_config:
                cv, ev = ckpt_train[fkey], expected_training_config[fkey]
                if (cv is None) != (ev is None):
                    raise ValueError(
                        f"Training config mismatch for '{fkey}': checkpoint has {cv!r}, current has {ev!r}."
                    )
                if cv is not None and not _float_close(cv, ev, tol=1e-9):
                    raise ValueError(
                        f"Training config mismatch for '{fkey}': checkpoint has {cv!r}, current has {ev!r}."
                    )
        for ikey in ("batch_size", "use_amp"):
            if ikey in ckpt_train and ikey in expected_training_config:
                if ckpt_train[ikey] != expected_training_config[ikey]:
                    raise ValueError(
                        f"Training config mismatch for '{ikey}': checkpoint has {ckpt_train[ikey]!r}, "
                        f"current has {expected_training_config[ikey]!r}."
                    )

    # Validate loss configuration when present
    ckpt_loss = ckpt.get("loss_config")
    if isinstance(ckpt_loss, dict) and isinstance(expected_loss_config, dict):
        for k, ckpt_val in ckpt_loss.items():
            if k not in expected_loss_config or ckpt_val is None:
                continue
            cur_val = expected_loss_config[k]
            if isinstance(ckpt_val, bool) or isinstance(cur_val, bool):
                if bool(ckpt_val) != bool(cur_val):
                    raise ValueError(
                        f"Loss configuration mismatch for '{k}': checkpoint has {ckpt_val!r}, "
                        f"current has {cur_val!r}."
                    )
            elif isinstance(ckpt_val, (int, float)) and isinstance(cur_val, (int, float)):
                if not _float_close(ckpt_val, cur_val, tol=1e-9):
                    raise ValueError(
                        f"Loss configuration mismatch for '{k}': checkpoint has {ckpt_val!r}, "
                        f"current has {cur_val!r}."
                    )
            elif ckpt_val != cur_val:
                raise ValueError(
                    f"Loss configuration mismatch for '{k}': checkpoint has {ckpt_val!r}, "
                    f"current has {cur_val!r}."
                )

    if expected_seed is not None and ckpt.get("seed") is not None:
        if int(ckpt["seed"]) != int(expected_seed):
            raise ValueError(
                f"Seed mismatch on resume: checkpoint was initialized with seed={ckpt['seed']}, "
                f"current run requested seed={expected_seed}."
            )


def save_checkpoint(
    path: Path,
    model: CustomCatCenterNet,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    epoch: int,
    best_val_loss: float,
    epochs_without_improvement: int,
    training_config: Dict[str, Any],
    preprocessing_config: Dict[str, Any],
    seed: int,
    history: List[Dict[str, Any]],
    scaler: Optional[Any] = None,
    dataloader_generator: Optional[torch.Generator] = None,
    augmenter: Optional[Any] = None,
    optimizer_name: Optional[str] = None,
    loss_config: Optional[Dict[str, Any]] = None,
    scheduler_name: Optional[str] = None,
    scheduler_total_epochs: Optional[int] = None,
) -> None:
    """Persist full training, RNG, augmentation RNG, scaler, generator, and config state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    aug_state = augmenter.get_state() if (augmenter is not None and hasattr(augmenter, "get_state")) else None
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "epochs_without_improvement": int(epochs_without_improvement),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "optimizer_name": (
            optimizer_name if optimizer_name is not None else optimizer.__class__.__name__.lower()
        ),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scheduler_name": scheduler_name,
        "scheduler_total_epochs": int(scheduler_total_epochs) if scheduler_total_epochs is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "dataloader_generator_state": (
            dataloader_generator.get_state() if dataloader_generator is not None else None
        ),
        "augmenter_rng_state": aug_state,
        "model_config": asdict(model.config),
        "class_mapping": model.config.class_mapping,
        "training_config": training_config,
        "preprocessing_config": preprocessing_config,
        "loss_config": loss_config,
        "seed": int(seed),
        "history": history,
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model: CustomCatCenterNet,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    dataloader_generator: Optional[torch.Generator] = None,
    augmenter: Optional[Any] = None,
    restore_rng: bool = True,
    expected_optimizer_name: Optional[str] = None,
    expected_scheduler_name: Optional[str] = None,
    expected_scheduler_epochs: Optional[int] = None,
    expected_training_config: Optional[Dict[str, Any]] = None,
    expected_preprocessing_config: Optional[Dict[str, Any]] = None,
    expected_loss_config: Optional[Dict[str, Any]] = None,
    expected_seed: Optional[int] = None,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Validate configuration compatibility first, then restore training & RNG states.

    Supports backward-compatible loading of older checkpoints where optional
    metadata/RNG/scaler/generator/augmenter fields are absent.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)

    validate_checkpoint_compatibility(
        ckpt=ckpt,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        expected_optimizer_name=expected_optimizer_name,
        expected_scheduler_name=expected_scheduler_name,
        expected_scheduler_epochs=expected_scheduler_epochs,
        expected_training_config=expected_training_config,
        expected_preprocessing_config=expected_preprocessing_config,
        expected_loss_config=expected_loss_config,
        expected_seed=expected_seed,
    )

    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    if restore_rng:
        if dataloader_generator is not None and ckpt.get("dataloader_generator_state") is not None:
            gen_state = ckpt["dataloader_generator_state"]
            if isinstance(gen_state, torch.Tensor):
                gen_state = gen_state.cpu()
            dataloader_generator.set_state(gen_state)
        if augmenter is not None and ckpt.get("augmenter_rng_state") is not None:
            if hasattr(augmenter, "set_state"):
                augmenter.set_state(ckpt["augmenter_rng_state"])
        if ckpt.get("python_rng_state") is not None:
            random.setstate(ckpt["python_rng_state"])
        if ckpt.get("numpy_rng_state") is not None:
            np.random.set_state(ckpt["numpy_rng_state"])
        if ckpt.get("torch_cpu_rng_state") is not None:
            cpu_state = ckpt["torch_cpu_rng_state"]
            if isinstance(cpu_state, torch.Tensor):
                cpu_state = cpu_state.cpu()
            torch.set_rng_state(cpu_state)
        if torch.cuda.is_available() and ckpt.get("torch_cuda_rng_state") is not None:
            cuda_states = [
                s.cpu() if isinstance(s, torch.Tensor) else s
                for s in ckpt["torch_cuda_rng_state"]
            ]
            torch.cuda.set_rng_state_all(cuda_states)

    return ckpt


# ---------------------------------------------------------------------------
# Manual Epoch Training & Validation Loops
# ---------------------------------------------------------------------------


def _assert_no_unresolved_collisions(metrics: Dict[str, Any], phase: str) -> None:
    cs = metrics.get("collision_stats", {})
    unresolved = int(cs.get("unresolved_instances", 0))
    if unresolved > 0:
        raise RuntimeError(
            f"[{phase}] Detected {unresolved} unresolved ground-truth instances due to "
            f"3x3 neighborhood saturation (collisions={cs.get('collision_count')}). "
            "Refusing to train on dropped/duplicated instances. Set output_stride=2 in "
            "config/model_config.json or increase spatial resolution."
        )


def _assert_finite_gradients(model: torch.nn.Module, stage: str) -> None:
    """Verify all existing trainable gradients are finite before optimizer update."""
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            if not torch.isfinite(param.grad).all():
                raise FloatingPointError(
                    f"[{stage}] Non-finite gradient detected for parameter '{name}' before optimizer step."
                )


def _assert_finite_parameters(model: torch.nn.Module, stage: str) -> None:
    """Verify all trainable model parameters remain finite after optimizer update."""
    for name, param in model.named_parameters():
        if param.requires_grad and not torch.isfinite(param.data).all():
            raise FloatingPointError(
                f"[{stage}] Non-finite parameter detected for '{name}' after optimizer step."
            )


def _step_non_amp(
    model: torch.nn.Module,
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    grad_clip_norm: Optional[float],
) -> None:
    """Execute non-AMP backward, gradient finiteness check, clip, step, and param check."""
    loss.backward()
    _assert_finite_gradients(model, stage="non-AMP training")
    if grad_clip_norm is not None and grad_clip_norm > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    _assert_finite_parameters(model, stage="non-AMP training")


def _step_amp(
    model: torch.nn.Module,
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    grad_clip_norm: Optional[float],
) -> None:
    """Execute AMP scaled backward, unscale, gradient check, clip, step, update, and param check.

    Note: By intentional fail-fast design, ``_assert_finite_gradients`` runs
    immediately after ``scaler.unscale_(optimizer)`` and before ``scaler.step(optimizer)``.
    Any non-finite (NaN/Inf) gradient therefore raises ``FloatingPointError`` and
    terminates training rather than allowing ``GradScaler`` to skip the step and
    back off its scale factor.
    """
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    # Fail-fast policy: abort on non-finite gradients before GradScaler overflow recovery
    _assert_finite_gradients(model, stage="AMP training")
    if grad_clip_norm is not None and grad_clip_norm > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    scaler.step(optimizer)
    scaler.update()
    _assert_finite_parameters(model, stage="AMP training")


def train_one_epoch(
    model: CustomCatCenterNet,
    loader: DataLoader,
    criterion: CatDetectionLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: Optional[float] = 10.0,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Run one manual training epoch with sample-weighted loss aggregation and numerical checks."""
    model.train()
    totals = {
        "total_loss": 0.0,
        "heatmap_loss": 0.0,
        "wh_loss": 0.0,
        "offset_loss": 0.0,
        "ciou_loss": 0.0,
    }
    num_batches = 0
    total_samples = 0
    assigned_total = 0
    collisions_total = 0
    amp_enabled = bool(use_amp and device.type == "cuda")
    active_scaler = scaler if (scaler is not None or not amp_enabled) else torch.amp.GradScaler("cuda")

    for batch in loader:
        images = batch["images"].to(device)
        boxes_batch = [b.to(device) for b in batch["boxes"]]
        bs = int(images.shape[0])
        if bs <= 0:
            raise RuntimeError("Received a batch with zero samples.")

        optimizer.zero_grad(set_to_none=True)

        if amp_enabled:
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss, metrics = criterion(outputs, boxes_batch)
            _assert_no_unresolved_collisions(metrics, phase="train")
            if not torch.isfinite(loss):
                raise FloatingPointError(f"[AMP training] Non-finite loss encountered: {metrics}")
            _step_amp(model, loss, optimizer, active_scaler, grad_clip_norm)
        else:
            outputs = model(images)
            loss, metrics = criterion(outputs, boxes_batch)
            _assert_no_unresolved_collisions(metrics, phase="train")
            if not torch.isfinite(loss):
                raise FloatingPointError(f"[non-AMP training] Non-finite loss encountered: {metrics}")
            _step_non_amp(model, loss, optimizer, grad_clip_norm)

        for k in totals:
            totals[k] += float(metrics[k]) * bs
        cs = metrics["collision_stats"]
        assigned_total += int(cs["assigned_instances"])
        collisions_total += int(cs["collision_count"])
        total_samples += bs
        num_batches += 1

    if total_samples == 0:
        raise RuntimeError(
            "train_one_epoch() received an empty loader (0 samples processed); refusing to return zero loss."
        )

    denom = float(total_samples)
    return {
        **{k: v / denom for k, v in totals.items()},
        "assigned_instances": assigned_total,
        "collision_count": collisions_total,
        "samples": total_samples,
        "batches": num_batches,
    }


def validate_one_epoch(
    model: CustomCatCenterNet,
    loader: DataLoader,
    criterion: CatDetectionLoss,
    device: torch.device,
) -> Dict[str, float]:
    """Run one deterministic validation epoch with sample-weighted loss aggregation."""
    model.eval()
    totals = {
        "total_loss": 0.0,
        "heatmap_loss": 0.0,
        "wh_loss": 0.0,
        "offset_loss": 0.0,
        "ciou_loss": 0.0,
    }
    num_batches = 0
    total_samples = 0
    assigned_total = 0
    collisions_total = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            boxes_batch = [b.to(device) for b in batch["boxes"]]
            bs = int(images.shape[0])
            if bs <= 0:
                raise RuntimeError("Received a batch with zero samples.")

            outputs = model(images)
            loss, metrics = criterion(outputs, boxes_batch)

            _assert_no_unresolved_collisions(metrics, phase="val")
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite validation loss encountered: {metrics}")

            for k in totals:
                totals[k] += float(metrics[k]) * bs
            cs = metrics["collision_stats"]
            assigned_total += int(cs["assigned_instances"])
            collisions_total += int(cs["collision_count"])
            total_samples += bs
            num_batches += 1

    if total_samples == 0:
        raise RuntimeError(
            "validate_one_epoch() received an empty loader (0 samples processed); refusing to return zero loss."
        )

    denom = float(total_samples)
    return {
        **{k: v / denom for k, v in totals.items()},
        "assigned_instances": assigned_total,
        "collision_count": collisions_total,
        "samples": total_samples,
        "batches": num_batches,
    }


# ---------------------------------------------------------------------------
# History Persistence, TensorBoard & Matplotlib Plots
# ---------------------------------------------------------------------------


def _save_history_csv(history: List[Dict[str, Any]], csv_path: Path) -> None:
    if not history:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(history[0].keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def save_training_plots(history: List[Dict[str, Any]], plots_dir: Path) -> None:
    """Save loss_curves.png, component_loss_curves.png, learning_rate_curve.png, epoch_time.png."""
    if not history:
        return
    plots_dir.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]

    # 1. Total train vs val loss
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [h["train_total_loss"] for h in history], label="Train Total Loss", lw=2)
    ax.plot(epochs, [h["val_total_loss"] for h in history], label="Val Total Loss", lw=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Total Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "loss_curves.png", dpi=130)
    plt.close(fig)

    # 2. Component losses
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    comps = [
        ("heatmap_loss", "Heatmap Focal Loss"),
        ("wh_loss", "Box WH SmoothL1 Loss"),
        ("offset_loss", "Center Offset SmoothL1 Loss"),
        ("ciou_loss", "Box CIoU Loss"),
    ]
    for ax, (key, title) in zip(axes.flat, comps):
        ax.plot(epochs, [h[f"train_{key}"] for h in history], label=f"Train {key}", lw=1.8)
        ax.plot(epochs, [h[f"val_{key}"] for h in history], label=f"Val {key}", lw=1.8)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "component_loss_curves.png", dpi=130)
    plt.close(fig)

    # 3. Learning rate curve
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, [h["lr"] for h in history], color="#7c3aed", lw=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "learning_rate_curve.png", dpi=130)
    plt.close(fig)

    # 4. Epoch duration
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(epochs, [h["epoch_seconds"] for h in history], color="#2563eb", alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Seconds")
    ax.set_title("Epoch Duration")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "epoch_time.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# DataLoader Builder with Explicit Generator
# ---------------------------------------------------------------------------


def _build_train_val_loaders(
    cfg: Dict[str, Any],
    prep_stats: Dict[str, Any],
    root: Path,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> Tuple[Dict[str, DataLoader], torch.Generator]:
    paths = cfg["paths"]
    prep = cfg["preprocessing"]
    aug_cfg = cfg["augmentation"]
    input_size = int(prep["input_width"])
    pad_value = int(prep["pad_value"])
    mean = prep_stats["mean"]
    std = prep_stats["std"]

    ann_path = root / paths["annotations_json"]
    splits_dir = root / paths["splits_dir"]

    train_aug = TrainingAugmenter(
        horizontal_flip_prob=aug_cfg["horizontal_flip_prob"],
        rotation_degrees=aug_cfg["rotation_degrees"],
        brightness_jitter=aug_cfg["brightness_jitter"],
        contrast_jitter=aug_cfg["contrast_jitter"],
        scale_range=aug_cfg["scale_range"],
        translate_fraction=aug_cfg["translate_fraction"],
        crop_prob=aug_cfg["crop_prob"],
        min_box_visibility=aug_cfg["min_box_visibility"],
        pad_value=pad_value,
        seed=seed,
    )

    train_ds = CatDetectionDataset(
        ann_path,
        split_json=splits_dir / "train.json",
        root=root,
        input_size=input_size,
        pad_value=pad_value,
        mean=mean,
        std=std,
        augmenter=train_aug,
    )
    val_ds = CatDetectionDataset(
        ann_path,
        split_json=splits_dir / "val.json",
        root=root,
        input_size=input_size,
        pad_value=pad_value,
        mean=mean,
        std=std,
        augmenter=None,
    )

    dl_generator = torch.Generator()
    dl_generator.manual_seed(seed)

    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=detection_collate_fn,
            worker_init_fn=seed_worker,
            generator=dl_generator,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=detection_collate_fn,
            worker_init_fn=seed_worker,
        ),
    }
    return loaders, dl_generator


# ---------------------------------------------------------------------------
# Full Training Orchestrator
# ---------------------------------------------------------------------------


def run_training(
    cfg: Dict[str, Any],
    model_cfg: ModelConfig,
    root: Path = PROJECT_ROOT,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    lr_override: Optional[float] = None,
    device_request: str = "auto",
    resume_path: Optional[Path] = None,
    use_amp: bool = True,
    stop_after_epoch: Optional[int] = None,
    val_metric_callback: Optional[Callable[[CustomCatCenterNet, DataLoader, torch.device], Dict[str, float]]] = None,
    loaders_override: Optional[Dict[str, DataLoader]] = None,
    preprocessing_stats_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute end-to-end training with validation, checkpointing, resume, and early stopping."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = resolve_device(device_request)

    train_cfg = dict(cfg["training"])
    epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    batch_size = int(batch_size_override if batch_size_override is not None else train_cfg["batch_size"])
    lr = float(lr_override if lr_override is not None else train_cfg["learning_rate"])
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    opt_name = str(train_cfg.get("optimizer", "adamw"))
    sched_name = str(train_cfg.get("scheduler", "cosine"))
    patience = int(train_cfg.get("early_stopping_patience", 18))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 10.0))
    save_every = int(train_cfg.get("save_every_epochs", 10))
    num_workers = int(train_cfg.get("num_workers", 0))

    if preprocessing_stats_override is not None:
        prep_stats = preprocessing_stats_override
    else:
        prep_json = root / "config" / "preprocessing_config.json"
        if prep_json.exists():
            prep_stats = json.loads(prep_json.read_text(encoding="utf-8"))
        else:
            prep_stats = compute_training_normalization_stats(
                root / cfg["paths"]["annotations_json"],
                root / cfg["paths"]["splits_dir"] / "train.json",
                root=root,
                input_size=int(cfg["preprocessing"]["input_width"]),
                pad_value=int(cfg["preprocessing"]["pad_value"]),
                save_path=prep_json,
            )

    if loaders_override is not None:
        loaders = loaders_override
        dl_generator = getattr(loaders["train"], "generator", None)
    else:
        loaders, dl_generator = _build_train_val_loaders(
            cfg, prep_stats, root=root, batch_size=batch_size, num_workers=num_workers, seed=seed
        )
    train_aug = getattr(getattr(loaders.get("train"), "dataset", None), "augmenter", None)

    # Enforce Stage 6 collision-safety policy: neighbor_fallback + overflow_policy='error'
    model_cfg.collision_strategy = "neighbor_fallback"
    model = CustomCatCenterNet(model_cfg).to(device)

    loss_cfg = cfg["loss"]
    effective_loss_cfg: Dict[str, Any] = {
        "focal_alpha": float(loss_cfg["focal_alpha"]),
        "focal_beta": float(loss_cfg["focal_beta"]),
        "lambda_heatmap": float(loss_cfg["lambda_heatmap"]),
        "lambda_wh": float(loss_cfg["lambda_wh"]),
        "lambda_offset": float(loss_cfg["lambda_offset"]),
        "use_ciou": bool(loss_cfg["use_ciou"]),
        "ciou_weight": float(loss_cfg["ciou_weight"]),
        "collision_strategy": "neighbor_fallback",
        "overflow_policy": "error",
    }
    criterion = CatDetectionLoss(**effective_loss_cfg)

    optimizer = build_optimizer(model, optimizer_name=opt_name, lr=lr, weight_decay=weight_decay)
    scheduler = build_scheduler(optimizer, scheduler_name=sched_name, epochs=epochs, lr=lr)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda") else None

    input_w = int(cfg["preprocessing"]["input_width"])
    input_h = int(cfg["preprocessing"].get("input_height", input_w))
    pad_value = int(cfg["preprocessing"]["pad_value"])
    effective_prep_cfg: Dict[str, Any] = {
        **prep_stats,
        "input_size": [input_h, input_w],
        "input_width": input_w,
        "input_height": input_h,
        "pad_value": pad_value,
        "mean": [float(v) for v in prep_stats["mean"]],
        "std": [float(v) for v in prep_stats["std"]],
    }
    effective_train_cfg: Dict[str, Any] = {
        **train_cfg,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "optimizer": opt_name,
        "scheduler": sched_name,
        "grad_clip_norm": grad_clip_norm,
        "device": str(device),
        "use_amp": bool(use_amp and device.type == "cuda"),
    }

    ckpt_dir = root / train_cfg.get("checkpoint_dir", "results/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "best_model.pth"
    last_ckpt_path = ckpt_dir / "last_checkpoint.pth"

    reports_dir = root / cfg["paths"]["reports_dir"]
    plots_dir = root / cfg["paths"]["plots_dir"]
    logs_dir = root / cfg["paths"]["logs_dir"]
    logs_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: List[Dict[str, Any]] = []

    if resume_path is not None:
        ckpt = load_checkpoint(
            Path(resume_path),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            dataloader_generator=dl_generator,
            augmenter=train_aug,
            restore_rng=True,
            expected_optimizer_name=opt_name,
            expected_scheduler_name=sched_name,
            expected_scheduler_epochs=epochs,
            expected_training_config=effective_train_cfg,
            expected_preprocessing_config=effective_prep_cfg,
            expected_loss_config=effective_loss_cfg,
            expected_seed=seed,
            map_location=device,
        )
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt["best_val_loss"])
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        history = list(ckpt.get("history", []))
        if history:
            best_row = min(history, key=lambda r: r["val_total_loss"])
            best_epoch = int(best_row["epoch"])

    def _persist_checkpoint(ckpt_target: Path, ep: int) -> None:
        save_checkpoint(
            ckpt_target,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=ep,
            best_val_loss=best_val_loss,
            epochs_without_improvement=epochs_without_improvement,
            training_config=effective_train_cfg,
            preprocessing_config=effective_prep_cfg,
            seed=seed,
            history=history,
            scaler=scaler,
            dataloader_generator=dl_generator,
            augmenter=train_aug,
            optimizer_name=opt_name,
            loss_config=effective_loss_cfg,
            scheduler_name=sched_name,
            scheduler_total_epochs=epochs,
        )

    writer = SummaryWriter(log_dir=str(logs_dir))
    stopped_early = False

    try:
        if start_epoch == 1 and len(loaders["train"]) > 0:
            # Capture and restore RNG/generator/augmenter state around preview logging
            # and use an isolated preview loader so training data order and augmentations
            # are completely unaffected by TensorBoard preview generation.
            saved_py_state = random.getstate()
            saved_np_state = np.random.get_state()
            saved_torch_cpu_state = torch.get_rng_state()
            saved_torch_cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            saved_dl_gen_state = dl_generator.get_state() if dl_generator is not None else None
            saved_aug_state = (
                train_aug.get_state() if (train_aug is not None and hasattr(train_aug, "get_state")) else None
            )
            try:
                train_loader = loaders["train"]
                preview_ds = getattr(train_loader, "dataset", None)
                if isinstance(train_loader, DataLoader) and preview_ds is not None:
                    preview_gen = torch.Generator()
                    preview_gen.manual_seed(seed + 10_000)
                    preview_loader = DataLoader(
                        preview_ds,
                        batch_size=min(4, max(1, batch_size)),
                        shuffle=False,
                        num_workers=0,
                        collate_fn=getattr(train_loader, "collate_fn", detection_collate_fn),
                        generator=preview_gen,
                    )
                    preview_batch = next(iter(preview_loader))
                else:
                    preview_batch = next(iter(train_loader))

                vis_imgs = []
                for img_t in preview_batch["images"][:4]:
                    rgb = denormalize_image_tensor(img_t, prep_stats["mean"], prep_stats["std"])
                    vis_imgs.append(torch.from_numpy(rgb.transpose(2, 0, 1)))
                if vis_imgs:
                    writer.add_images("train/augmented_samples", torch.stack(vis_imgs, dim=0), global_step=0)
            finally:
                if saved_dl_gen_state is not None and dl_generator is not None:
                    dl_generator.set_state(saved_dl_gen_state)
                if saved_aug_state is not None and train_aug is not None and hasattr(train_aug, "set_state"):
                    train_aug.set_state(saved_aug_state)
                random.setstate(saved_py_state)
                np.random.set_state(saved_np_state)
                torch.set_rng_state(saved_torch_cpu_state)
                if saved_torch_cuda_state is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(saved_torch_cuda_state)

        end_epoch = min(epochs, int(stop_after_epoch)) if stop_after_epoch is not None else epochs
        for epoch in range(start_epoch, end_epoch + 1):
            t_start = time.perf_counter()

            train_stats = train_one_epoch(
                model=model,
                loader=loaders["train"],
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                grad_clip_norm=grad_clip_norm,
                scaler=scaler,
                use_amp=use_amp,
            )
            val_stats = validate_one_epoch(
                model=model,
                loader=loaders["val"],
                criterion=criterion,
                device=device,
            )

            extra_val_metrics: Dict[str, float] = {}
            if val_metric_callback is not None:
                extra_val_metrics = val_metric_callback(model, loaders["val"], device)

            current_lr = float(optimizer.param_groups[0]["lr"])
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_stats["total_loss"])
                else:
                    scheduler.step()

            duration = time.perf_counter() - t_start
            row: Dict[str, Any] = {
                "epoch": epoch,
                "lr": current_lr,
                "epoch_seconds": round(duration, 4),
                "train_total_loss": round(train_stats["total_loss"], 6),
                "train_heatmap_loss": round(train_stats["heatmap_loss"], 6),
                "train_wh_loss": round(train_stats["wh_loss"], 6),
                "train_offset_loss": round(train_stats["offset_loss"], 6),
                "train_ciou_loss": round(train_stats["ciou_loss"], 6),
                "train_assigned_instances": int(train_stats["assigned_instances"]),
                "train_collisions": int(train_stats["collision_count"]),
                "val_total_loss": round(val_stats["total_loss"], 6),
                "val_heatmap_loss": round(val_stats["heatmap_loss"], 6),
                "val_wh_loss": round(val_stats["wh_loss"], 6),
                "val_offset_loss": round(val_stats["offset_loss"], 6),
                "val_ciou_loss": round(val_stats["ciou_loss"], 6),
                "val_assigned_instances": int(val_stats["assigned_instances"]),
                "val_collisions": int(val_stats["collision_count"]),
                **extra_val_metrics,
            }
            history.append(row)

            for key in ("total_loss", "heatmap_loss", "wh_loss", "offset_loss", "ciou_loss"):
                writer.add_scalar(f"train/{key}", train_stats[key], epoch)
                writer.add_scalar(f"val/{key}", val_stats[key], epoch)
            writer.add_scalar("train/lr", current_lr, epoch)
            writer.add_scalar("train/epoch_seconds", duration, epoch)
            writer.add_scalar("train/assigned_instances", train_stats["assigned_instances"], epoch)
            writer.add_scalar("train/collisions", train_stats["collision_count"], epoch)
            for mk, mv in extra_val_metrics.items():
                writer.add_scalar(f"val/{mk}", mv, epoch)

            if val_stats["total_loss"] < best_val_loss - 1e-6:
                best_val_loss = val_stats["total_loss"]
                best_epoch = epoch
                epochs_without_improvement = 0
                _persist_checkpoint(best_ckpt_path, epoch)
            else:
                epochs_without_improvement += 1

            _persist_checkpoint(last_ckpt_path, epoch)
            if save_every > 0 and epoch % save_every == 0:
                _persist_checkpoint(ckpt_dir / f"checkpoint_epoch_{epoch:03d}.pth", epoch)

            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"train={train_stats['total_loss']:.4f} "
                f"(hm={train_stats['heatmap_loss']:.4f}, wh={train_stats['wh_loss']:.4f}, "
                f"off={train_stats['offset_loss']:.4f}, ciou={train_stats['ciou_loss']:.4f}) | "
                f"val={val_stats['total_loss']:.4f} | lr={current_lr:.6f} | {duration:.2f}s",
                flush=True,
            )

            if epochs_without_improvement >= patience:
                stopped_early = True
                print(
                    f"[early_stopping] No val_total_loss improvement for {patience} epochs. Stopping at epoch {epoch}.",
                    flush=True,
                )
                break
    finally:
        writer.close()

    _save_history_csv(history, reports_dir / "training_history.csv")
    save_training_plots(history, plots_dir)

    return {
        "device": str(device),
        "epochs_completed": history[-1]["epoch"] if history else 0,
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CustomCatCenterNet from scratch.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mcfg_path = args.model_config or (args.root / cfg["paths"]["model_config"])
    model_cfg = ModelConfig.from_json(mcfg_path)

    summary = run_training(
        cfg=cfg,
        model_cfg=model_cfg,
        root=args.root,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        lr_override=args.lr,
        device_request=args.device,
        resume_path=args.resume,
        use_amp=not args.no_amp,
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "history"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
