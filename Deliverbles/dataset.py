"""Stage 3: Custom PyTorch Dataset, letterbox preprocessing, training-only
normalization statistics, and geometry-consistent bounding-box augmentations.

Supports single-cat, multi-cat (N >= 1), and negative (N = 0) images.
All paths resolve portably across Windows and Google Colab via pathlib.Path.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Coordinate & Letterbox Geometry Utilities
# ---------------------------------------------------------------------------


def cxcywh_norm_to_xyxy_px(
    boxes_norm: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Convert [N, 4] normalized [cx, cy, w, h] to pixel [x1, y1, x2, y2]."""
    if boxes_norm.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    b = np.asarray(boxes_norm, dtype=np.float32).reshape(-1, 4)
    cx = b[:, 0] * float(width)
    cy = b[:, 1] * float(height)
    bw = b[:, 2] * float(width)
    bh = b[:, 3] * float(height)
    x1 = cx - 0.5 * bw
    y1 = cy - 0.5 * bh
    x2 = cx + 0.5 * bw
    y2 = cy + 0.5 * bh
    return np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)


def xyxy_px_to_cxcywh_norm(
    boxes_xyxy: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Convert [N, 4] pixel [x1, y1, x2, y2] to normalized [cx, cy, w, h]."""
    if boxes_xyxy.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    b = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    w_f = float(width)
    h_f = float(height)
    bw = np.maximum(0.0, b[:, 2] - b[:, 0])
    bh = np.maximum(0.0, b[:, 3] - b[:, 1])
    cx = (b[:, 0] + 0.5 * bw) / w_f
    cy = (b[:, 1] + 0.5 * bh) / h_f
    return np.stack([cx, cy, bw / w_f, bh / h_f], axis=1).astype(np.float32)


def clip_and_filter_xyxy_px(
    boxes_xyxy: np.ndarray,
    width: int,
    height: int,
    orig_areas: Optional[np.ndarray] = None,
    min_visibility: float = 0.0,
    min_box_px: float = 2.0,
) -> np.ndarray:
    """Clip [N, 4] pixel boxes to [0, width] x [0, height] and drop degenerate boxes."""
    if boxes_xyxy.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    b = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4).copy()
    b[:, 0] = np.clip(b[:, 0], 0.0, float(width))
    b[:, 2] = np.clip(b[:, 2], 0.0, float(width))
    b[:, 1] = np.clip(b[:, 1], 0.0, float(height))
    b[:, 3] = np.clip(b[:, 3], 0.0, float(height))

    bw = b[:, 2] - b[:, 0]
    bh = b[:, 3] - b[:, 1]
    keep = (bw >= min_box_px) & (bh >= min_box_px)

    if orig_areas is not None and min_visibility > 0.0:
        clipped_area = bw * bh
        vis = clipped_area / np.maximum(orig_areas, 1e-6)
        keep = keep & (vis >= min_visibility)

    return b[keep].astype(np.float32)


def letterbox_image_and_boxes(
    image_rgb: np.ndarray,
    boxes_cxcywh_norm: np.ndarray,
    target_size: int = 256,
    pad_value: int = 114,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Resize RGB image to target_size x target_size preserving aspect ratio via padding.

    Returns:
        canvas: uint8 RGB array of shape (target_size, target_size, 3)
        boxes_out: float32 array [N, 4] in normalized [cx, cy, w, h] on the letterboxed canvas
        meta: dict with scale, pad_x, pad_y, orig_w, orig_h, target_size
    """
    orig_h, orig_w = image_rgb.shape[:2]
    scale = min(float(target_size) / float(orig_w), float(target_size) / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2

    canvas = np.full((target_size, target_size, 3), pad_value, dtype=np.uint8)
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized

    if boxes_cxcywh_norm.size == 0:
        boxes_out = np.zeros((0, 4), dtype=np.float32)
    else:
        xyxy_orig = cxcywh_norm_to_xyxy_px(boxes_cxcywh_norm, orig_w, orig_h)
        # Apply exact pixel scale used during resize (new_w/orig_w, new_h/orig_h) + pad offset
        sx = float(new_w) / float(orig_w)
        sy = float(new_h) / float(orig_h)
        xyxy_lb = xyxy_orig.copy()
        xyxy_lb[:, [0, 2]] = xyxy_lb[:, [0, 2]] * sx + float(pad_left)
        xyxy_lb[:, [1, 3]] = xyxy_lb[:, [1, 3]] * sy + float(pad_top)
        xyxy_lb = clip_and_filter_xyxy_px(xyxy_lb, target_size, target_size, min_box_px=1.0)
        boxes_out = xyxy_px_to_cxcywh_norm(xyxy_lb, target_size, target_size)

    meta = {
        "scale": float(scale),
        "scale_x": float(new_w) / float(orig_w),
        "scale_y": float(new_h) / float(orig_h),
        "pad_x": float(pad_left),
        "pad_y": float(pad_top),
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "target_size": int(target_size),
    }
    return canvas, boxes_out, meta


def unletterbox_xyxy_px(
    boxes_xyxy_lb: np.ndarray,
    meta: Dict[str, Any],
) -> np.ndarray:
    """Map [N, 4] pixel [x1, y1, x2, y2] in letterboxed space back to original image pixels."""
    if boxes_xyxy_lb.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    b = np.asarray(boxes_xyxy_lb, dtype=np.float32).reshape(-1, 4).copy()
    pad_x = float(meta["pad_x"])
    pad_y = float(meta["pad_y"])
    sx = float(meta.get("scale_x", meta["scale"]))
    sy = float(meta.get("scale_y", meta["scale"]))
    orig_w = int(meta["orig_w"])
    orig_h = int(meta["orig_h"])

    b[:, [0, 2]] = (b[:, [0, 2]] - pad_x) / max(sx, 1e-8)
    b[:, [1, 3]] = (b[:, [1, 3]] - pad_y) / max(sy, 1e-8)
    return clip_and_filter_xyxy_px(b, orig_w, orig_h, min_box_px=0.0)


# ---------------------------------------------------------------------------
# Deterministic Geometry & Photometric Augmentation Primitives
# ---------------------------------------------------------------------------


def apply_horizontal_flip(
    image: np.ndarray, boxes_norm: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Flip RGB image horizontally and mirror normalized cx coordinates."""
    flipped = np.ascontiguousarray(image[:, ::-1, :])
    if boxes_norm.size == 0:
        return flipped, np.zeros((0, 4), dtype=np.float32)
    b = boxes_norm.copy()
    b[:, 0] = 1.0 - b[:, 0]
    return flipped, b.astype(np.float32)


def apply_affine_rotation_scale_translate(
    image: np.ndarray,
    boxes_norm: np.ndarray,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    tx_frac: float = 0.0,
    ty_frac: float = 0.0,
    pad_value: int = 114,
    min_visibility: float = 0.30,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply combined rotation, scaling, and translation around image center.

    Transforms the 4 corners of each box using the exact 2x3 affine matrix,
    takes the tight axis-aligned bounding box, clips to bounds, and drops
    boxes whose visible fraction falls below min_visibility.
    """
    h, w = image.shape[:2]
    cx_img, cy_img = w * 0.5, h * 0.5
    M = cv2.getRotationMatrix2D((cx_img, cy_img), angle_deg, scale)
    M[0, 2] += tx_frac * w
    M[1, 2] += ty_frac * h

    warped = cv2.warpAffine(
        image,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(pad_value, pad_value, pad_value),
    )

    if boxes_norm.size == 0:
        return warped, np.zeros((0, 4), dtype=np.float32)

    xyxy = cxcywh_norm_to_xyxy_px(boxes_norm, w, h)
    # Build [N, 4, 3] homogeneous corners for exact corner transformation
    x1, y1, x2, y2 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
    corners = np.stack(
        [
            np.stack([x1, y1], axis=1),
            np.stack([x2, y1], axis=1),
            np.stack([x2, y2], axis=1),
            np.stack([x1, y2], axis=1),
        ],
        axis=1,
    )  # [N, 4, 2]
    ones = np.ones((corners.shape[0], 4, 1), dtype=np.float32)
    homo = np.concatenate([corners, ones], axis=2)  # [N, 4, 3]
    transformed = np.matmul(homo, M.T)  # [N, 4, 2]

    nx1 = transformed[:, :, 0].min(axis=1)
    ny1 = transformed[:, :, 1].min(axis=1)
    nx2 = transformed[:, :, 0].max(axis=1)
    ny2 = transformed[:, :, 1].max(axis=1)
    new_xyxy = np.stack([nx1, ny1, nx2, ny2], axis=1)

    # Expected area after scaling for visibility check
    expected_areas = np.maximum(1.0, (x2 - x1) * (y2 - y1) * (scale ** 2))
    clipped = clip_and_filter_xyxy_px(
        new_xyxy, w, h, orig_areas=expected_areas, min_visibility=min_visibility, min_box_px=2.0
    )
    return warped, xyxy_px_to_cxcywh_norm(clipped, w, h)


def apply_crop(
    image: np.ndarray,
    boxes_norm: np.ndarray,
    crop_xyxy_px: Tuple[int, int, int, int],
    min_visibility: float = 0.40,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop image to [x1, y1, x2, y2] pixels and resize back to original HxW.

    Boxes outside the crop or clipped below min_visibility are removed.
    """
    h, w = image.shape[:2]
    cx1, cy1, cx2, cy2 = [int(v) for v in crop_xyxy_px]
    cx1 = max(0, min(w - 2, cx1))
    cy1 = max(0, min(h - 2, cy1))
    cx2 = max(cx1 + 2, min(w, cx2))
    cy2 = max(cy1 + 2, min(h, cy2))

    crop_w = cx2 - cx1
    crop_h = cy2 - cy1
    cropped = image[cy1:cy2, cx1:cx2]
    resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    if boxes_norm.size == 0:
        return resized, np.zeros((0, 4), dtype=np.float32)

    xyxy = cxcywh_norm_to_xyxy_px(boxes_norm, w, h)
    orig_areas = np.maximum(1.0, (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]))

    shifted = xyxy.copy()
    shifted[:, [0, 2]] -= float(cx1)
    shifted[:, [1, 3]] -= float(cy1)

    clipped = clip_and_filter_xyxy_px(
        shifted, crop_w, crop_h, orig_areas=orig_areas, min_visibility=min_visibility, min_box_px=2.0
    )
    if clipped.size == 0:
        return resized, np.zeros((0, 4), dtype=np.float32)

    # Rescale from crop_w x crop_h back to w x h
    clipped[:, [0, 2]] *= float(w) / float(crop_w)
    clipped[:, [1, 3]] *= float(h) / float(crop_h)
    return resized, xyxy_px_to_cxcywh_norm(clipped, w, h)


def apply_brightness_contrast(
    image: np.ndarray, brightness_factor: float = 1.0, contrast_factor: float = 1.0
) -> np.ndarray:
    """Adjust brightness and contrast on uint8 RGB image without altering boxes."""
    arr = image.astype(np.float32)
    arr = arr * float(brightness_factor)
    mean = arr.mean(axis=(0, 1), keepdims=True)
    arr = (arr - mean) * float(contrast_factor) + mean
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


class TrainingAugmenter:
    """Stochastic training-only augmentation pipeline preserving bounding boxes."""

    def __init__(
        self,
        horizontal_flip_prob: float = 0.5,
        rotation_degrees: float = 10.0,
        brightness_jitter: float = 0.2,
        contrast_jitter: float = 0.2,
        scale_range: Sequence[float] = (0.85, 1.15),
        translate_fraction: float = 0.08,
        crop_prob: float = 0.35,
        min_box_visibility: float = 0.40,
        pad_value: int = 114,
        seed: Optional[int] = None,
    ) -> None:
        self.hflip_prob = float(horizontal_flip_prob)
        self.rotation_degrees = float(rotation_degrees)
        self.brightness_jitter = float(brightness_jitter)
        self.contrast_jitter = float(contrast_jitter)
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.translate_fraction = float(translate_fraction)
        self.crop_prob = float(crop_prob)
        self.min_box_visibility = float(min_box_visibility)
        self.pad_value = int(pad_value)
        self.rng = random.Random(seed)

    def seed(self, seed: Optional[int] = None) -> None:
        """Reset the augmentation RNG seed (e.g., per DataLoader worker)."""
        self.rng.seed(seed)

    def get_state(self) -> Any:
        """Return serializable internal RNG state for checkpointing."""
        return self.rng.getstate()

    def set_state(self, state: Any) -> None:
        """Restore internal RNG state saved in a training checkpoint."""
        self.rng.setstate(state)

    def __call__(
        self, image: np.ndarray, boxes_norm: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        img = image.copy()
        boxes = boxes_norm.copy() if boxes_norm.size else np.zeros((0, 4), dtype=np.float32)

        # 1. Horizontal flip
        if self.rng.random() < self.hflip_prob:
            img, boxes = apply_horizontal_flip(img, boxes)

        # 2. Moderate rotation, scaling, and translation (retry safely if all GT boxes drop)
        angle = self.rng.uniform(-self.rotation_degrees, self.rotation_degrees)
        scale = self.rng.uniform(self.scale_range[0], self.scale_range[1])
        tx = self.rng.uniform(-self.translate_fraction, self.translate_fraction)
        ty = self.rng.uniform(-self.translate_fraction, self.translate_fraction)

        warped_img, warped_boxes = apply_affine_rotation_scale_translate(
            img,
            boxes,
            angle_deg=angle,
            scale=scale,
            tx_frac=tx,
            ty_frac=ty,
            pad_value=self.pad_value,
            min_visibility=self.min_box_visibility,
        )
        # Preserve positive targets: only accept warp if all boxes remain or image was negative
        if boxes.shape[0] == 0 or warped_boxes.shape[0] == boxes.shape[0]:
            img, boxes = warped_img, warped_boxes

        # 3. Carefully controlled random crop (must keep all cat instances >= min_box_visibility)
        if self.rng.random() < self.crop_prob:
            h, w = img.shape[:2]
            for _ in range(8):
                crop_scale = self.rng.uniform(0.75, 0.95)
                cw = max(32, int(round(w * crop_scale)))
                ch = max(32, int(round(h * crop_scale)))
                x1 = self.rng.randint(0, max(0, w - cw))
                y1 = self.rng.randint(0, max(0, h - ch))
                c_img, c_boxes = apply_crop(
                    img, boxes, (x1, y1, x1 + cw, y1 + ch), min_visibility=self.min_box_visibility
                )
                if boxes.shape[0] == 0 or c_boxes.shape[0] == boxes.shape[0]:
                    img, boxes = c_img, c_boxes
                    break

        # 4. Brightness and contrast photometric jitter
        bf = 1.0 + self.rng.uniform(-self.brightness_jitter, self.brightness_jitter)
        cf = 1.0 + self.rng.uniform(-self.contrast_jitter, self.contrast_jitter)
        img = apply_brightness_contrast(img, brightness_factor=bf, contrast_factor=cf)

        return img, boxes


# ---------------------------------------------------------------------------
# Normalization Statistics Computation (Training Set Only)
# ---------------------------------------------------------------------------


def compute_training_normalization_stats(
    annotations_json: Path,
    train_split_json: Path,
    root: Path = PROJECT_ROOT,
    input_size: int = 256,
    pad_value: int = 114,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute per-channel RGB mean and std EXCLUSIVELY from the training split.

    Stats are computed after EXIF-corrected RGB loading and letterbox resizing
    into [0, 1] float range, matching exact model input distribution.
    """
    coco = json.loads(Path(annotations_json).read_text(encoding="utf-8"))
    split_data = json.loads(Path(train_split_json).read_text(encoding="utf-8"))
    train_ids = {int(item["image_id"]) for item in split_data["images"]}
    img_map = {int(im["id"]): im for im in coco["images"]}

    sum_c = np.zeros(3, dtype=np.float64)
    sum_sq_c = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for iid in sorted(train_ids):
        im = img_map[iid]
        img_path = Path(im["file_name"])
        if not img_path.is_absolute():
            img_path = root / img_path
        with Image.open(img_path) as pil_im:
            rgb = np.asarray(ImageOps.exif_transpose(pil_im).convert("RGB"), dtype=np.uint8)
        lb, _, _ = letterbox_image_and_boxes(
            rgb, np.zeros((0, 4), dtype=np.float32), target_size=input_size, pad_value=pad_value
        )
        arr01 = lb.astype(np.float64) / 255.0
        sum_c += arr01.sum(axis=(0, 1))
        sum_sq_c += (arr01 ** 2).sum(axis=(0, 1))
        total_pixels += arr01.shape[0] * arr01.shape[1]

    mean = (sum_c / max(total_pixels, 1)).tolist()
    var = np.maximum(1e-8, (sum_sq_c / max(total_pixels, 1)) - np.square(mean))
    std = np.sqrt(var).tolist()

    stats = {
        "computed_from_split": "train",
        "num_train_images": len(train_ids),
        "input_size": [input_size, input_size],
        "pad_value": int(pad_value),
        "mean": [round(float(m), 6) for m in mean],
        "std": [round(float(s), 6) for s in std],
    }
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def normalize_image_tensor(
    image_uint8: np.ndarray, mean: Sequence[float], std: Sequence[float]
) -> torch.Tensor:
    """Convert uint8 HxWx3 RGB image to normalized float32 CHW tensor."""
    arr = np.asarray(image_uint8, dtype=np.float32) / 255.0
    m = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    s = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - m) / np.maximum(s, 1e-6)
    chw = np.transpose(norm, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw)).to(torch.float32)


def denormalize_image_tensor(
    tensor_chw: torch.Tensor, mean: Sequence[float], std: Sequence[float]
) -> np.ndarray:
    """Invert normalize_image_tensor back to uint8 HxWx3 RGB image for visualization."""
    arr = tensor_chw.detach().cpu().numpy().transpose(1, 2, 0)
    m = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    s = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    restored = np.clip((arr * s + m) * 255.0, 0.0, 255.0)
    return restored.astype(np.uint8)


# ---------------------------------------------------------------------------
# PyTorch Dataset & Collate Function
# ---------------------------------------------------------------------------


class CatDetectionDataset(Dataset):
    """PyTorch Dataset reading verified COCO JSON annotations and split manifests.

    Supports arbitrary numbers of cat bounding boxes per image (0, 1, 2, 3+)
    so the same Dataset works seamlessly for both the initial single-cat
    experiment and multi-cat expansion.
    """

    def __init__(
        self,
        annotations_json: Path,
        split_json: Optional[Path] = None,
        root: Path = PROJECT_ROOT,
        input_size: int = 256,
        pad_value: int = 114,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
        augmenter: Optional[Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> None:
        self.root = Path(root)
        self.input_size = int(input_size)
        self.pad_value = int(pad_value)
        self.mean = [float(v) for v in mean]
        self.std = [float(v) for v in std]
        self.augmenter = augmenter

        coco = json.loads(Path(annotations_json).read_text(encoding="utf-8"))
        allowed_ids: Optional[set] = None
        if split_json is not None:
            sp = json.loads(Path(split_json).read_text(encoding="utf-8"))
            allowed_ids = {int(item["image_id"]) for item in sp["images"]}

        anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            iid = int(ann["image_id"])
            anns_by_img.setdefault(iid, []).append(ann)

        self.samples: List[Dict[str, Any]] = []
        for im in coco.get("images", []):
            iid = int(im["id"])
            if allowed_ids is not None and iid not in allowed_ids:
                continue
            w_img, h_img = int(im["width"]), int(im["height"])
            boxes_norm: List[List[float]] = []
            for ann in anns_by_img.get(iid, []):
                if int(ann.get("category_id", -1)) != 0:
                    continue
                x, y, bw, bh = [float(v) for v in ann["bbox"]]
                if bw <= 0.0 or bh <= 0.0:
                    continue
                boxes_norm.append(
                    [
                        (x + 0.5 * bw) / float(w_img),
                        (y + 0.5 * bh) / float(h_img),
                        bw / float(w_img),
                        bh / float(h_img),
                    ]
                )
            self.samples.append(
                {
                    "image_id": iid,
                    "file_name": im["file_name"],
                    "width": w_img,
                    "height": h_img,
                    "category_tag": im.get("category_tag", "negative" if not boxes_norm else "cat"),
                    "boxes_norm": np.asarray(boxes_norm, dtype=np.float32).reshape(-1, 4)
                    if boxes_norm
                    else np.zeros((0, 4), dtype=np.float32),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        rec = self.samples[index]
        img_path = Path(rec["file_name"])
        if not img_path.is_absolute():
            img_path = self.root / img_path

        with Image.open(img_path) as pil_im:
            rgb = np.asarray(ImageOps.exif_transpose(pil_im).convert("RGB"), dtype=np.uint8)

        lb_img, lb_boxes, lb_meta = letterbox_image_and_boxes(
            rgb,
            rec["boxes_norm"],
            target_size=self.input_size,
            pad_value=self.pad_value,
        )

        if self.augmenter is not None:
            lb_img, lb_boxes = self.augmenter(lb_img, lb_boxes)

        img_tensor = normalize_image_tensor(lb_img, self.mean, self.std)
        boxes_tensor = (
            torch.from_numpy(np.ascontiguousarray(lb_boxes)).to(torch.float32)
            if lb_boxes.size
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        labels_tensor = torch.zeros((boxes_tensor.shape[0],), dtype=torch.int64)

        return {
            "image": img_tensor,
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": rec["image_id"],
            "file_name": rec["file_name"],
            "category_tag": rec["category_tag"],
            "meta": lb_meta,
        }


def seed_worker(worker_id: int) -> None:
    """Initialize independent Python, NumPy, and augmentation RNGs per DataLoader worker.

    When ``num_workers > 0`` and ``persistent_workers=False`` (default), PyTorch
    draws a fresh ``base_seed`` from the DataLoader's ``generator`` at the start
    of each epoch and assigns ``worker_info.seed = base_seed + worker_id``.
    Seeding ``dataset.augmenter`` here guarantees independent worker streams
    that differ across epochs and remain reproducible across checkpoint resumes
    when the DataLoader generator state is restored.

    Limitation: with ``num_workers > 0`` and ``persistent_workers=True``, workers
    do not re-run ``worker_init_fn`` between epochs and keep private RNG state
    across epoch boundaries, so exact resume reproducibility across workers
    requires ``persistent_workers=False`` (or ``num_workers=0``).
    """
    _ = worker_id  # worker_info.seed already incorporates worker_id
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is None:
        return
    worker_seed = int(worker_info.seed)
    random.seed(worker_seed)
    np.random.seed(worker_seed % (2**32))
    ds = worker_info.dataset
    while not hasattr(ds, "augmenter") and hasattr(ds, "dataset"):
        ds = ds.dataset
    aug = getattr(ds, "augmenter", None)
    if aug is not None and hasattr(aug, "seed"):
        aug.seed(worker_seed)


def detection_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-length bounding-box targets alongside stacked [B, 3, H, W] images."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    return {
        "images": images,
        "boxes": [item["boxes"] for item in batch],
        "labels": [item["labels"] for item in batch],
        "image_ids": [item["image_id"] for item in batch],
        "file_names": [item["file_name"] for item in batch],
        "category_tags": [item["category_tag"] for item in batch],
        "metas": [item["meta"] for item in batch],
    }


def build_dataloaders(
    cfg: Dict[str, Any],
    preprocessing_stats: Dict[str, Any],
    root: Path = PROJECT_ROOT,
    batch_size: Optional[int] = None,
    num_workers: int = 0,
) -> Dict[str, DataLoader]:
    """Construct train (augmented), val (deterministic), and test (deterministic) DataLoaders."""
    paths = cfg["paths"]
    prep = cfg["preprocessing"]
    aug_cfg = cfg["augmentation"]
    bs = int(batch_size or cfg["training"]["batch_size"])
    input_size = int(prep["input_width"])
    pad_value = int(prep["pad_value"])
    mean = preprocessing_stats["mean"]
    std = preprocessing_stats["std"]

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
        seed=int(cfg["project"]["seed"]),
    )

    datasets = {
        "train": CatDetectionDataset(
            ann_path,
            split_json=splits_dir / "train.json",
            root=root,
            input_size=input_size,
            pad_value=pad_value,
            mean=mean,
            std=std,
            augmenter=train_aug,
        ),
        "val": CatDetectionDataset(
            ann_path,
            split_json=splits_dir / "val.json",
            root=root,
            input_size=input_size,
            pad_value=pad_value,
            mean=mean,
            std=std,
            augmenter=None,
        ),
        "test": CatDetectionDataset(
            ann_path,
            split_json=splits_dir / "test.json",
            root=root,
            input_size=input_size,
            pad_value=pad_value,
            mean=mean,
            std=std,
            augmenter=None,
        ),
    }

    dl_generator = torch.Generator()
    dl_generator.manual_seed(int(cfg["project"]["seed"]))

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=bs,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=detection_collate_fn,
            worker_init_fn=seed_worker,
            generator=dl_generator,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=bs,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=detection_collate_fn,
            worker_init_fn=seed_worker,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=bs,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=detection_collate_fn,
            worker_init_fn=seed_worker,
        ),
    }
