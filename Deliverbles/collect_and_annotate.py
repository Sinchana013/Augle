"""Stage 2: Image collection, validation, deduplication, annotation proposals,
review support, collision diagnostics, and cluster-aware dataset splitting.

Primary sources: Wikimedia Commons and Openverse.
Proposals (annotations/proposals.json) are strictly separated from manually
verified ground truth (annotations/annotations.json).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import time
import urllib.parse
import urllib.robotparser
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import requests
import yaml
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default_config.yaml"

SOURCES_CSV_COLUMNS = [
    "image_id",
    "rel_path",
    "source_platform",
    "query_category",
    "query_subcategory",
    "query_text",
    "source_url",
    "page_url",
    "author",
    "license",
    "width",
    "height",
    "file_sha256",
    "pixel_sha256",
    "phash",
    "dhash",
    "validation_status",
    "failure_reason",
    "collected_at_utc",
]

WILD_CAT_EXCLUSION_KEYWORDS = (
    "lion",
    "tiger",
    "cheetah",
    "leopard",
    "jaguar",
    "panther",
    "cougar",
    "puma",
    "lynx",
    "bobcat",
    "caracal",
    "serval",
    "ocelot",
    "snow_leopard",
    "clouded_leopard",
    "wildcat",
)

MULTI_CAT_EXCLUSION_KEYWORDS = (
    "two_cats",
    "two cats",
    "two%20cats",
    "three_cats",
    "three cats",
    "kittens",
    "litter",
    "pair_of_cats",
    "group_of_cats",
    "cats_together",
)

NON_REAL_CAT_EXCLUSION_KEYWORDS = (
    "painting",
    "drawing",
    "illustration",
    "engraving",
    "etching",
    "mural",
    "graffiti",
    "sculpture",
    "statue",
    "conference",
    "plaque",
    "screenshot",
    "diagram",
    "cartoon",
    "mosaic",
    "dpla",
    "rijksmuseum",
    "caterpillar",
    "catamaran",
    "cathedral",
    "catalogue",
    "category",
    "anatomy",
    "skeleton",
    "digestive",
    "collage",
    "diagram",
    "stamp",
    "postage",
    "specimen",
    "museum",
)

# Each entry is (subcategory, query_text) to guarantee balanced round-robin diversity.
DEFAULT_QUERY_SPECS: Dict[str, List[Tuple[str, str]]] = {
    "single_cat": [
        ("sitting_tabby", "Felis catus tabby sitting"),
        ("outdoor_garden", "Felis catus outdoor garden"),
        ("indoor_sofa", "domestic cat on sofa"),
        ("black_cat", "black cat Felis catus"),
        ("ginger_cat", "orange tabby cat outdoor"),
        ("calico_tuxedo", "tuxedo cat Felis catus"),
        ("siamese_breed", "siamese cat Felis catus"),
        ("persian_longhair", "persian cat Felis catus"),
        ("sleeping_cat", "sleeping domestic cat"),
        ("walking_cat", "walking domestic cat"),
        ("cat_and_car", "cat next to car"),
        ("small_far_cat", "stray cat street"),
        ("window_light", "cat sitting window"),
        ("white_cat", "white cat Felis catus"),
        ("maine_coon", "maine coon cat"),
        ("grass_cat", "cat in grass Felis catus"),
    ],
    "two_cats": [
        ("two_cats", "two cats together"),
        ("two_cats", "two cats sitting"),
        ("two_cats", "pair of domestic cats"),
    ],
    "three_plus_cats": [
        ("three_plus_cats", "three cats together"),
        ("three_plus_cats", "group of cats"),
    ],
    "negative": [
        ("car_vehicle", "sedan car parked street"),
        ("car_vehicle", "automobile car driveway"),
        ("dog", "dog sitting outdoor"),
        ("dog", "golden retriever dog portrait"),
        ("fox", "red fox wildlife"),
        ("plush_toy", "stuffed teddy bear toy"),
        ("plush_toy", "plush stuffed animal toy"),
        ("room_furniture", "empty living room sofa"),
        ("room_furniture", "wooden dining room chair"),
        ("person", "person standing street portrait"),
        ("other_animal_object", "rabbit outdoor grass"),
        ("other_animal_object", "squirrel tree branch"),
    ],
}


# ---------------------------------------------------------------------------
# Configuration & Portable Path Utilities
# ---------------------------------------------------------------------------


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load YAML project configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_path(rel_or_abs: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a relative path against project root for Windows/Colab portability."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (root / p)


def to_portable_rel_path(path: Path, root: Path = PROJECT_ROOT) -> str:
    """Return a POSIX-style relative path string from project root."""
    return path.resolve().relative_to(root.resolve()).as_posix()


def ensure_project_dirs(cfg: Dict[str, Any], root: Path = PROJECT_ROOT) -> None:
    """Create standard project directories if they do not exist."""
    paths = cfg["paths"]
    for key in (
        "data_dir",
        "images_dir",
        "positive_dir",
        "negative_dir",
        "splits_dir",
        "results_dir",
        "plots_dir",
        "predictions_dir",
        "reports_dir",
        "logs_dir",
        "package_dir",
    ):
        resolve_project_path(paths[key], root).mkdir(parents=True, exist_ok=True)
    resolve_project_path(paths["proposals_json"], root).parent.mkdir(parents=True, exist_ok=True)
    resolve_project_path(paths["annotations_json"], root).parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Coordinate Conversion & Bounding Box Validation
# ---------------------------------------------------------------------------


def coco_bbox_to_norm_cxcywh(
    bbox_xywh: Sequence[float], img_width: int, img_height: int
) -> List[float]:
    """Convert COCO pixel [x_min, y_min, w, h] to normalized [cx, cy, w, h] in [0, 1]."""
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions: {img_width}x{img_height}")
    x_min, y_min, w, h = [float(v) for v in bbox_xywh]
    cx = (x_min + 0.5 * w) / float(img_width)
    cy = (y_min + 0.5 * h) / float(img_height)
    nw = w / float(img_width)
    nh = h / float(img_height)
    return [cx, cy, nw, nh]


def norm_cxcywh_to_coco_bbox(
    norm_box: Sequence[float], img_width: int, img_height: int
) -> List[float]:
    """Convert normalized [cx, cy, w, h] in [0, 1] to COCO pixel [x_min, y_min, w, h]."""
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions: {img_width}x{img_height}")
    cx, cy, nw, nh = [float(v) for v in norm_box]
    w_px = nw * float(img_width)
    h_px = nh * float(img_height)
    x_min = (cx - 0.5 * nw) * float(img_width)
    y_min = (cy - 0.5 * nh) * float(img_height)
    return [x_min, y_min, w_px, h_px]


def is_valid_norm_box(box: Sequence[float], eps: float = 1e-6) -> Tuple[bool, str]:
    """Validate normalized [cx, cy, w, h] bounding box."""
    if len(box) != 4:
        return False, "box_length_not_4"
    cx, cy, w, h = [float(v) for v in box]
    if any(math.isnan(v) or math.isinf(v) for v in (cx, cy, w, h)):
        return False, "non_finite_values"
    if w <= eps or h <= eps:
        return False, "zero_or_negative_area"
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    if x1 < -1e-4 or y1 < -1e-4 or x2 > 1.0 + 1e-4 or y2 > 1.0 + 1e-4:
        return False, "out_of_range_0_1"
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        return False, "center_or_size_out_of_range"
    return True, "ok"


def is_valid_coco_bbox(
    bbox_xywh: Sequence[float], img_width: int, img_height: int
) -> Tuple[bool, str]:
    """Validate pixel-space COCO [x_min, y_min, w, h] box against image dimensions."""
    if len(bbox_xywh) != 4:
        return False, "box_length_not_4"
    x, y, w, h = [float(v) for v in bbox_xywh]
    if any(math.isnan(v) or math.isinf(v) for v in (x, y, w, h)):
        return False, "non_finite_values"
    if w <= 0.0 or h <= 0.0:
        return False, "zero_or_negative_area"
    if x < -1e-3 or y < -1e-3 or (x + w) > img_width + 1e-3 or (y + h) > img_height + 1e-3:
        return False, "out_of_image_bounds"
    return True, "ok"


# ---------------------------------------------------------------------------
# Image Validation, EXIF Normalization & Perceptual Hashing
# ---------------------------------------------------------------------------


def compute_dhash(pil_rgb: Image.Image, hash_size: int = 8) -> str:
    """Compute 64-bit difference hash (dHash) as a 16-char hex string."""
    gray = pil_rgb.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def compute_phash(pil_rgb: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """Compute 64-bit DCT perceptual hash (pHash) as a 16-char hex string."""
    img_size = hash_size * highfreq_factor
    gray = pil_rgb.convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float32)
    dct = cv2.dct(arr)
    dct_low = dct[:hash_size, :hash_size]
    # Exclude DC term [0, 0] when computing median for brightness invariance
    flat = dct_low.flatten()
    med = float(np.median(flat[1:]))
    bits = dct_low > med
    val = 0
    for b in bits.flatten():
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Compute Hamming distance between two 64-bit hex hash strings."""
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def validate_and_decode_image_bytes(
    raw_bytes: bytes,
    min_width: int = 320,
    min_height: int = 320,
) -> Tuple[Optional[Image.Image], Dict[str, Any]]:
    """Validate raw image bytes, apply EXIF orientation, convert to RGB, and hash."""
    if not raw_bytes:
        return None, {"valid": False, "reason": "empty_bytes"}

    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            oriented = ImageOps.exif_transpose(img)
            rgb_img = oriented.convert("RGB")
            rgb_img.load()
    except Exception as exc:
        return None, {"valid": False, "reason": f"corrupt_or_unreadable:{type(exc).__name__}"}

    w, h = rgb_img.size
    if w < min_width or h < min_height:
        return None, {
            "valid": False,
            "reason": f"insufficient_resolution:{w}x{h}<{min_width}x{min_height}",
            "width": w,
            "height": h,
            "file_sha256": file_sha256,
        }

    pixel_sha256 = hashlib.sha256(rgb_img.tobytes()).hexdigest()
    phash = compute_phash(rgb_img)
    dhash = compute_dhash(rgb_img)

    return rgb_img, {
        "valid": True,
        "reason": "ok",
        "width": w,
        "height": h,
        "file_sha256": file_sha256,
        "pixel_sha256": pixel_sha256,
        "phash": phash,
        "dhash": dhash,
    }


# ---------------------------------------------------------------------------
# Robots.txt & Rate-Limited Collectors (Wikimedia Commons & Openverse)
# ---------------------------------------------------------------------------


class RobotsPolicyChecker:
    """Caches robots.txt policies per domain and checks crawl permissions."""

    def __init__(self, user_agent: str, timeout: float = 4.0) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self._cache: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}

    def can_fetch(self, url: str) -> bool:
        parsed = urllib.parse.urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return False
        base = f"{parsed.scheme}://{parsed.netloc}"
        if base not in self._cache:
            rp = urllib.robotparser.RobotFileParser()
            robots_url = f"{base}/robots.txt"
            try:
                resp = requests.get(
                    robots_url,
                    headers={"User-Agent": self.user_agent},
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                    self._cache[base] = rp
                else:
                    self._cache[base] = None
            except Exception:
                self._cache[base] = None
        rp_cached = self._cache[base]
        if rp_cached is None:
            return True
        return rp_cached.can_fetch(self.user_agent, url)


def fetch_wikimedia_candidates(
    query: str,
    limit: int = 30,
    user_agent: str = "MultiCatAcademicResearchCollector/1.0",
    delay: float = 0.5,
) -> List[Dict[str, Any]]:
    """Query Wikimedia Commons API for full-resolution image metadata."""
    endpoint = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": 6,  # File namespace
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrlimit": min(limit, 50),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
    }
    headers = {"User-Agent": user_agent}
    time.sleep(delay)
    resp = requests.get(endpoint, params=params, headers=headers, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    pages = data.get("query", {}).get("pages", {})
    results: List[Dict[str, Any]] = []
    for page in pages.values():
        infos = page.get("imageinfo", [])
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime", "")
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        file_bytes = int(info.get("size") or 0)
        if file_bytes > 12 * 1024 * 1024:
            continue
        ext = info.get("extmetadata", {})
        artist_raw = ext.get("Artist", {}).get("value", "unknown")
        # Strip simple HTML tags from Wikimedia artist metadata
        artist_clean = _strip_html(str(artist_raw))[:120]
        license_name = ext.get("LicenseShortName", {}).get("value", "unknown")
        results.append(
            {
                "source_platform": "wikimedia_commons",
                "title": str(page.get("title", "")),
                "source_url": info.get("url", ""),
                "page_url": info.get("descriptionurl", ""),
                "author": artist_clean or "unknown",
                "license": str(license_name),
                "reported_width": int(info.get("width") or 0),
                "reported_height": int(info.get("height") or 0),
                "query_text": query,
            }
        )
    return results


def fetch_openverse_candidates(
    query: str,
    limit: int = 30,
    user_agent: str = "MultiCatAcademicResearchCollector/1.0",
    delay: float = 0.5,
) -> List[Dict[str, Any]]:
    """Query Openverse public API for full-resolution openly licensed images."""
    endpoint = "https://api.openverse.org/v1/images/"
    params = {
        "q": query,
        "page_size": min(limit, 50),
        "mature": "false",
    }
    headers = {"User-Agent": user_agent}
    time.sleep(delay)
    resp = requests.get(endpoint, params=params, headers=headers, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    results: List[Dict[str, Any]] = []
    for item in data.get("results", []):
        src_url = item.get("url") or ""
        if not src_url:
            continue
        lic = item.get("license", "unknown")
        lic_ver = item.get("license_version", "")
        lic_full = f"{lic} {lic_ver}".strip()
        results.append(
            {
                "source_platform": "openverse",
                "title": str(item.get("title") or ""),
                "source_url": src_url,
                "page_url": item.get("foreign_landing_url", ""),
                "author": str(item.get("creator") or "unknown")[:120],
                "license": lic_full or "unknown",
                "reported_width": int(item.get("width") or 0),
                "reported_height": int(item.get("height") or 0),
                "query_text": query,
            }
        )
    return results


def _strip_html(text: str) -> str:
    out: List[str] = []
    in_tag = False
    for ch in text:
        if ch == "<":
            in_tag = True
        elif ch == ">":
            in_tag = False
        elif not in_tag:
            out.append(ch)
    return " ".join("".join(out).split())


def download_image_bytes(
    url: str,
    user_agent: str,
    robots: Optional[RobotsPolicyChecker] = None,
    use_playwright: bool = False,
    timeout: float = 10.0,
    max_bytes: int = 12 * 1024 * 1024,
) -> Tuple[Optional[bytes], str]:
    """Download image bytes respecting robots.txt, optionally via Playwright."""
    if robots is not None and not robots.can_fetch(url):
        return None, "blocked_by_robots_txt"

    if use_playwright:
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(user_agent=user_agent)
                page = context.new_page()
                response = page.goto(url, timeout=int(timeout * 1000), wait_until="load")
                if response is None or not response.ok:
                    status = response.status if response else "no_response"
                    browser.close()
                    return None, f"playwright_http_{status}"
                body = response.body()
                browser.close()
                return body, "ok"
        except ImportError:
            pass
        except Exception as exc:
            return None, f"playwright_error:{type(exc).__name__}"

    try:
        for attempt in range(2):
            resp = requests.get(
                url,
                headers={"User-Agent": user_agent},
                timeout=timeout,
                stream=True,
            )
            if resp.status_code == 429 and attempt == 0:
                retry_after = min(float(resp.headers.get("Retry-After", "3")), 5.0)
                time.sleep(retry_after)
                continue
            break
        if resp.status_code != 200:
            return None, f"http_{resp.status_code}"
        ctype = resp.headers.get("Content-Type", "").lower()
        if ctype and not ("image/" in ctype or "octet-stream" in ctype):
            return None, f"non_image_content_type:{ctype}"
        clen = resp.headers.get("Content-Length")
        if clen and clen.isdigit() and int(clen) > max_bytes:
            return None, "exceeds_max_file_size"
        chunks = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > max_bytes:
                return None, "exceeds_max_file_size"
            chunks.append(chunk)
        return b"".join(chunks), "ok"
    except Exception as exc:
        return None, f"download_error:{type(exc).__name__}"


def _read_existing_sources(sources_csv: Path) -> List[Dict[str, str]]:
    if not sources_csv.exists():
        return []
    with open(sources_csv, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_sources(sources_csv: Path, rows: List[Dict[str, Any]]) -> None:
    sources_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(sources_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SOURCES_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in SOURCES_CSV_COLUMNS})


def _should_skip_candidate_metadata(cand: Dict[str, Any], category: str) -> Optional[str]:
    """Filter wild cats, multi-cat hits, and non-photographic art in single_cat mode."""
    blob = " ".join(
        [
            str(cand.get("source_url", "")),
            str(cand.get("page_url", "")),
            str(cand.get("title", "")),
        ]
    ).lower()
    if category == "single_cat":
        for kw in WILD_CAT_EXCLUSION_KEYWORDS:
            if kw in blob:
                return f"excluded_wild_cat_keyword:{kw}"
        for kw in MULTI_CAT_EXCLUSION_KEYWORDS:
            if kw in blob:
                return f"excluded_multi_cat_keyword:{kw}"
        for kw in NON_REAL_CAT_EXCLUSION_KEYWORDS:
            if kw in blob:
                return f"excluded_non_real_cat_keyword:{kw}"
        # Require an explicit cat-related token in title/URL so off-topic photos are skipped
        cat_tokens = ("cat", "kitten", "felis", "feline", "tabby", "siamese", "persian", "calico", "maine_coon", "katze", "chat", "gato", "gatto")
        if not any(tok in blob for tok in cat_tokens):
            return "excluded_missing_cat_token"
    return None


def collect_images(
    cfg: Dict[str, Any],
    root: Path = PROJECT_ROOT,
    max_per_category: Optional[Dict[str, int]] = None,
    use_playwright: bool = False,
) -> Dict[str, Any]:
    """Collect validated, deduplicated images from Wikimedia Commons & Openverse.

    Uses round-robin sampling across query subcategories so positive scenes
    and negative subcategories remain balanced.
    """
    ensure_project_dirs(cfg, root)
    col_cfg = cfg["collection"]
    min_w = int(col_cfg["min_width"])
    min_h = int(col_cfg["min_height"])
    delay = float(col_cfg["request_delay_seconds"])
    user_agent = str(col_cfg["user_agent"])
    phash_thresh = int(col_cfg["near_duplicate_phash_threshold"])
    dhash_thresh = int(col_cfg["near_duplicate_dhash_threshold"])

    targets = dict(col_cfg["target_counts"])
    if max_per_category:
        targets.update(max_per_category)

    sources_csv = resolve_project_path(cfg["paths"]["sources_csv"], root)
    existing_rows = _read_existing_sources(sources_csv)

    seen_urls = {r["source_url"] for r in existing_rows if r.get("source_url")}
    seen_pixel_hashes = {
        r["pixel_sha256"]
        for r in existing_rows
        if r.get("validation_status") == "valid" and r.get("pixel_sha256")
    }
    accepted_phashes = [
        (r["image_id"], r["phash"], r["dhash"])
        for r in existing_rows
        if r.get("validation_status") == "valid" and r.get("phash") and r.get("dhash")
    ]
    cat_counts = Counter(
        r["query_category"]
        for r in existing_rows
        if r.get("validation_status") == "valid"
    )
    subcat_counts = Counter(
        (r["query_category"], r.get("query_subcategory", ""))
        for r in existing_rows
        if r.get("validation_status") == "valid"
    )
    next_id = 1 + max(
        [int(r["image_id"]) for r in existing_rows if str(r.get("image_id", "")).isdigit()] + [0]
    )

    robots = RobotsPolicyChecker(user_agent=user_agent)
    stats = Counter()
    new_rows: List[Dict[str, Any]] = []

    for category, target_n in targets.items():
        if target_n <= 0:
            continue
        query_specs = DEFAULT_QUERY_SPECS.get(category, [])
        if not query_specs:
            continue
        print(f"[collect] Category={category} target={target_n} current={cat_counts[category]}", flush=True)

        # Fetch candidate pools per query first, then round-robin across subcategories
        pools: List[Tuple[str, str, List[Dict[str, Any]]]] = []
        distinct_subcats = max(1, len({sc for sc, _ in query_specs}))
        per_subcat_cap = max(1, target_n // distinct_subcats)
        fetch_limit = max(8, min(35, math.ceil(target_n / max(1, len(query_specs))) * 4))

        for subcat, query in query_specs:
            if cat_counts[category] >= target_n:
                break
            per_platform: List[List[Dict[str, Any]]] = []
            for platform in col_cfg["sources"]:
                try:
                    if platform == "wikimedia_commons":
                        per_platform.append(
                            fetch_wikimedia_candidates(
                                query, limit=fetch_limit, user_agent=user_agent, delay=delay
                            )
                        )
                    elif platform == "openverse":
                        per_platform.append(
                            fetch_openverse_candidates(
                                query, limit=fetch_limit, user_agent=user_agent, delay=delay
                            )
                        )
                except Exception as exc:
                    stats[f"api_error_{platform}_{type(exc).__name__}"] += 1

            interleaved: List[Dict[str, Any]] = []
            max_len = max((len(lst) for lst in per_platform), default=0)
            for idx in range(max_len):
                for lst in per_platform:
                    if idx < len(lst):
                        interleaved.append(lst[idx])
            pools.append((subcat, query, interleaved))

        # Round-robin across pools, prioritizing subcategories with fewer images
        progress_made = True
        while cat_counts[category] < target_n and progress_made:
            progress_made = False
            ordered_pools = sorted(pools, key=lambda item: subcat_counts[(category, item[0])])
            under_cap_with_cands = any(
                cands and subcat_counts[(category, sc)] < per_subcat_cap
                for sc, _, cands in ordered_pools
            )
            for subcat, query, cand_list in ordered_pools:
                if cat_counts[category] >= target_n:
                    break
                if under_cap_with_cands and subcat_counts[(category, subcat)] >= per_subcat_cap:
                    continue

                while cand_list and cat_counts[category] < target_n:
                    cand = cand_list.pop(0)
                    progress_made = True
                    src_url = cand["source_url"]
                    if not src_url or src_url in seen_urls:
                        continue
                    seen_urls.add(src_url)

                    skip_reason = _should_skip_candidate_metadata(cand, category)
                    if skip_reason is not None:
                        stats[skip_reason.split(":")[0]] += 1
                        continue

                    rw = cand.get("reported_width", 0)
                    rh = cand.get("reported_height", 0)
                    if (rw and rw < min_w) or (rh and rh < min_h):
                        stats["rejected_reported_small"] += 1
                        continue

                    time.sleep(delay)
                    raw_bytes, dl_status = download_image_bytes(
                        src_url,
                        user_agent=user_agent,
                        robots=robots,
                        use_playwright=use_playwright,
                    )
                    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    if raw_bytes is None:
                        stats[f"download_fail_{dl_status}"] += 1
                        new_rows.append(
                            {
                                "image_id": "",
                                "rel_path": "",
                                "source_platform": cand["source_platform"],
                                "query_category": category,
                                "query_subcategory": subcat,
                                "query_text": query,
                                "source_url": src_url,
                                "page_url": cand["page_url"],
                                "author": cand["author"],
                                "license": cand["license"],
                                "width": 0,
                                "height": 0,
                                "file_sha256": "",
                                "pixel_sha256": "",
                                "phash": "",
                                "dhash": "",
                                "validation_status": "rejected",
                                "failure_reason": dl_status,
                                "collected_at_utc": timestamp,
                            }
                        )
                        continue

                    rgb_img, meta = validate_and_decode_image_bytes(
                        raw_bytes, min_width=min_w, min_height=min_h
                    )
                    if rgb_img is None:
                        stats[f"invalid_{meta['reason'].split(':')[0]}"] += 1
                        new_rows.append(
                            {
                                "image_id": "",
                                "rel_path": "",
                                "source_platform": cand["source_platform"],
                                "query_category": category,
                                "query_subcategory": subcat,
                                "query_text": query,
                                "source_url": src_url,
                                "page_url": cand["page_url"],
                                "author": cand["author"],
                                "license": cand["license"],
                                "width": meta.get("width", 0),
                                "height": meta.get("height", 0),
                                "file_sha256": meta.get("file_sha256", ""),
                                "pixel_sha256": "",
                                "phash": "",
                                "dhash": "",
                                "validation_status": "rejected",
                                "failure_reason": meta["reason"],
                                "collected_at_utc": timestamp,
                            }
                        )
                        continue

                    if meta["pixel_sha256"] in seen_pixel_hashes:
                        stats["rejected_exact_duplicate"] += 1
                        new_rows.append(
                            {
                                "image_id": "",
                                "rel_path": "",
                                "source_platform": cand["source_platform"],
                                "query_category": category,
                                "query_subcategory": subcat,
                                "query_text": query,
                                "source_url": src_url,
                                "page_url": cand["page_url"],
                                "author": cand["author"],
                                "license": cand["license"],
                                "width": meta["width"],
                                "height": meta["height"],
                                "file_sha256": meta["file_sha256"],
                                "pixel_sha256": meta["pixel_sha256"],
                                "phash": meta["phash"],
                                "dhash": meta["dhash"],
                                "validation_status": "rejected",
                                "failure_reason": "exact_duplicate",
                                "collected_at_utc": timestamp,
                            }
                        )
                        continue

                    near_dup_match = None
                    for prev_id, prev_phash, prev_dhash in accepted_phashes:
                        if (
                            hamming_distance_hex(meta["phash"], prev_phash) <= phash_thresh
                            and hamming_distance_hex(meta["dhash"], prev_dhash) <= dhash_thresh
                        ):
                            near_dup_match = prev_id
                            break

                    if near_dup_match is not None:
                        stats["rejected_near_duplicate"] += 1
                        new_rows.append(
                            {
                                "image_id": "",
                                "rel_path": "",
                                "source_platform": cand["source_platform"],
                                "query_category": category,
                                "query_subcategory": subcat,
                                "query_text": query,
                                "source_url": src_url,
                                "page_url": cand["page_url"],
                                "author": cand["author"],
                                "license": cand["license"],
                                "width": meta["width"],
                                "height": meta["height"],
                                "file_sha256": meta["file_sha256"],
                                "pixel_sha256": meta["pixel_sha256"],
                                "phash": meta["phash"],
                                "dhash": meta["dhash"],
                                "validation_status": "rejected",
                                "failure_reason": f"near_duplicate_of:{near_dup_match}",
                                "collected_at_utc": timestamp,
                            }
                        )
                        continue

                    img_id = next_id
                    next_id += 1
                    sub_dir = (
                        resolve_project_path(cfg["paths"]["negative_dir"], root)
                        if category == "negative"
                        else resolve_project_path(cfg["paths"]["positive_dir"], root) / category
                    )
                    sub_dir.mkdir(parents=True, exist_ok=True)
                    out_path = sub_dir / f"img_{img_id:05d}.jpg"
                    rgb_img.save(out_path, format="JPEG", quality=95)

                    seen_pixel_hashes.add(meta["pixel_sha256"])
                    accepted_phashes.append((str(img_id), meta["phash"], meta["dhash"]))
                    cat_counts[category] += 1
                    subcat_counts[(category, subcat)] += 1
                    stats["accepted_valid"] += 1

                    new_rows.append(
                        {
                            "image_id": img_id,
                            "rel_path": to_portable_rel_path(out_path, root),
                            "source_platform": cand["source_platform"],
                            "query_category": category,
                            "query_subcategory": subcat,
                            "query_text": query,
                            "source_url": src_url,
                            "page_url": cand["page_url"],
                            "author": cand["author"],
                            "license": cand["license"],
                            "width": meta["width"],
                            "height": meta["height"],
                            "file_sha256": meta["file_sha256"],
                            "pixel_sha256": meta["pixel_sha256"],
                            "phash": meta["phash"],
                            "dhash": meta["dhash"],
                            "validation_status": "valid",
                            "failure_reason": "",
                            "collected_at_utc": timestamp,
                        }
                    )
                    print(
                        f"  + saved id={img_id} ({category}/{subcat} {cat_counts[category]}/{target_n}) from {cand['source_platform']}",
                        flush=True,
                    )
                    _write_sources(sources_csv, existing_rows + new_rows)
                    break  # Move to next subcategory pool in round-robin

    all_rows = existing_rows + new_rows
    _write_sources(sources_csv, all_rows)
    return {
        "valid_counts_by_query_category": dict(cat_counts),
        "valid_counts_by_subcategory": {
            f"{k[0]}/{k[1]}": v for k, v in sorted(subcat_counts.items())
        },
        "collection_events": dict(stats),
        "total_sources_rows": len(all_rows),
    }


# ---------------------------------------------------------------------------
# Near-Duplicate Clustering (Union-Find)
# ---------------------------------------------------------------------------


def build_near_duplicate_clusters(
    records: Sequence[Dict[str, Any]],
    phash_threshold: int = 6,
    dhash_threshold: int = 6,
) -> Tuple[Dict[int, str], Dict[str, Any]]:
    """Group images into near-duplicate connected components using pHash & dHash.

    Returns:
        image_id_to_cluster_id: mapping from image_id -> deterministic cluster string
        summary: exact duplicates, near-duplicate pairs, cluster counts
    """
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    exact_pairs: List[Tuple[int, int]] = []
    near_pairs: List[Tuple[int, int, int, int]] = []

    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = records[i], records[j]
            if ri.get("pixel_sha256") and ri.get("pixel_sha256") == rj.get("pixel_sha256"):
                union(i, j)
                exact_pairs.append((int(ri["image_id"]), int(rj["image_id"])))
                continue
            if ri.get("phash") and rj.get("phash") and ri.get("dhash") and rj.get("dhash"):
                dp = hamming_distance_hex(ri["phash"], rj["phash"])
                dd = hamming_distance_hex(ri["dhash"], rj["dhash"])
                if dp <= phash_threshold or dd <= dhash_threshold:
                    union(i, j)
                    near_pairs.append((int(ri["image_id"]), int(rj["image_id"]), dp, dd))

    groups: Dict[int, List[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        groups[find(idx)].append(int(rec["image_id"]))

    img_to_cluster: Dict[int, str] = {}
    multi_clusters: List[List[int]] = []
    for root_idx, member_ids in sorted(groups.items()):
        cid = f"cluster_{min(member_ids):05d}"
        for mid in member_ids:
            img_to_cluster[mid] = cid
        if len(member_ids) > 1:
            multi_clusters.append(sorted(member_ids))

    summary = {
        "total_images": n,
        "total_clusters": len(groups),
        "exact_duplicate_pairs": exact_pairs,
        "near_duplicate_pairs": [
            {"image_a": a, "image_b": b, "phash_dist": dp, "dhash_dist": dd}
            for a, b, dp, dd in near_pairs
        ],
        "non_singleton_clusters": multi_clusters,
    }
    return img_to_cluster, summary


# ---------------------------------------------------------------------------
# Annotation Proposals (proposals.json) & Master Verified Annotations (annotations.json)
# ---------------------------------------------------------------------------


def build_coco_skeleton(description: str) -> Dict[str, Any]:
    """Create a COCO-compatible dictionary for single-class cat detection (0 = cat)."""
    return {
        "info": {
            "description": description,
            "version": "1.0",
            "date_created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "licenses": [],
        "categories": [{"id": 0, "name": "cat", "supercategory": "animal"}],
        "images": [],
        "annotations": [],
    }


def generate_proposals_from_sources(
    cfg: Dict[str, Any],
    root: Path = PROJECT_ROOT,
    use_grounding_dino: bool = True,
) -> Dict[str, Any]:
    """Generate raw bounding-box proposals in annotations/proposals.json.

    Never writes to annotations/annotations.json; proposals remain strictly
    separated until reviewed and promoted.
    """
    sources_csv = resolve_project_path(cfg["paths"]["sources_csv"], root)
    rows = [r for r in _read_existing_sources(sources_csv) if r.get("validation_status") == "valid"]
    proposals = build_coco_skeleton("Raw foundation-model cat detection proposals (UNVERIFIED)")

    processor = None
    model = None
    device = "cpu"
    if use_grounding_dino:
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            model_id = cfg["collection"]["grounding_dino_model_id"]
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    model_id, local_files_only=True
                ).to(device)
            except Exception:
                processor = AutoProcessor.from_pretrained(model_id)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
            model.eval()
        except Exception as exc:
            raise RuntimeError(
                "Grounding DINO proposal generation requires `transformers` and model weights "
                f"({cfg['collection']['grounding_dino_model_id']}). Error: {exc}"
            ) from exc

    ann_id = 1
    box_thresh = float(cfg["collection"]["proposal_box_threshold"])
    text_thresh = float(cfg["collection"]["proposal_text_threshold"])

    for row in rows:
        img_id = int(row["image_id"])
        img_path = resolve_project_path(row["rel_path"], root)
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size

        proposals["images"].append(
            {
                "id": img_id,
                "file_name": row["rel_path"],
                "width": w,
                "height": h,
                "query_category": row.get("query_category", ""),
                "annotation_status": "proposed",
                "annotation_source": "grounding_dino" if use_grounding_dino else "empty_template",
            }
        )

        if use_grounding_dino and processor is not None and model is not None:
            import inspect
            import torch

            proc_img = rgb
            if device == "cpu" and max(w, h) > 640:
                scale_p = 640.0 / float(max(w, h))
                proc_img = rgb.resize(
                    (max(1, int(round(w * scale_p))), max(1, int(round(h * scale_p)))),
                    Image.Resampling.BILINEAR,
                )
            proc_kwargs: Dict[str, Any] = {"images": proc_img, "text": "cat.", "return_tensors": "pt"}
            if device == "cpu":
                proc_kwargs["size"] = {"shortest_edge": 400, "longest_edge": 640}
            inputs = processor(**proc_kwargs).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            target_sizes = torch.tensor([[h, w]], device=device)
            sig_params = inspect.signature(
                processor.post_process_grounded_object_detection
            ).parameters
            post_kwargs: Dict[str, Any] = {
                "text_threshold": text_thresh,
                "target_sizes": target_sizes,
            }
            if "threshold" in sig_params:
                post_kwargs["threshold"] = box_thresh
            else:
                post_kwargs["box_threshold"] = box_thresh
            res = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                **post_kwargs,
            )[0]
            if len(proposals["images"]) % 10 == 0:
                print(
                    f"[propose] processed {len(proposals['images'])}/{len(rows)} images...",
                    flush=True,
                )
            for box, score in zip(res["boxes"].tolist(), res["scores"].tolist()):
                x1, y1, x2, y2 = box
                x1 = max(0.0, min(float(w), x1))
                y1 = max(0.0, min(float(h), y1))
                x2 = max(0.0, min(float(w), x2))
                y2 = max(0.0, min(float(h), y2))
                bw, bh = x2 - x1, y2 - y1
                if bw <= 1.0 or bh <= 1.0:
                    continue
                coco_box = [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)]
                norm_box = [round(v, 6) for v in coco_bbox_to_norm_cxcywh(coco_box, w, h)]
                proposals["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 0,
                        "category_name": "cat",
                        "bbox": coco_box,
                        "normalized_bbox": norm_box,
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                        "score": round(float(score), 4),
                        "status": "proposed",
                        "source": "grounding_dino",
                    }
                )
                ann_id += 1

    out_path = resolve_project_path(cfg["paths"]["proposals_json"], root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(proposals, f, indent=2)
    return {
        "proposals_path": to_portable_rel_path(out_path, root),
        "images": len(proposals["images"]),
        "proposed_boxes": len(proposals["annotations"]),
    }


def derive_cat_count_category(num_cats: int) -> str:
    """Assign ground-truth image category strictly from verified cat box count."""
    if num_cats <= 0:
        return "negative"
    if num_cats == 1:
        return "single_cat"
    if num_cats == 2:
        return "two_cats"
    return "three_plus_cats"


def generate_annotation_review_html(
    coco_source_path: Path,
    output_html_path: Path,
    root: Path = PROJECT_ROOT,
) -> Path:
    """Create a self-contained HTML5 Canvas reviewer for inspecting/editing boxes
    and exporting verified COCO annotations to annotations/annotations.json.
    """
    with open(coco_source_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # Compute relative paths from the HTML file's directory to images
    html_dir = output_html_path.resolve().parent
    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)

    payload = []
    for img in coco.get("images", []):
        abs_img = resolve_project_path(img["file_name"], root).resolve()
        rel_from_html = Path(
            os_relpath_safe(abs_img, html_dir)
        ).as_posix()
        payload.append(
            {
                "id": int(img["id"]),
                "file_name": img["file_name"],
                "src": rel_from_html,
                "width": int(img["width"]),
                "height": int(img["height"]),
                "status": img.get("annotation_status", "proposed"),
                "boxes": [
                    {
                        "bbox": ann["bbox"],
                        "score": ann.get("score", 1.0),
                        "source": ann.get("source", "proposed"),
                    }
                    for ann in anns_by_img[int(img["id"])]
                ],
            }
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Multi-Cat Annotation Reviewer</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 16px; background: #111827; color: #f3f4f6; }}
  .bar {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }}
  button {{ padding: 8px 12px; border: 0; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  .primary {{ background: #2563eb; color: #fff; }}
  .good {{ background: #16a34a; color: #fff; }}
  .warn {{ background: #d97706; color: #fff; }}
  .danger {{ background: #dc2626; color: #fff; }}
  canvas {{ border: 1px solid #374151; background: #000; max-width: 100%; cursor: crosshair; }}
  .meta {{ font-size: 13px; color: #cbd5e1; margin-top: 8px; }}
</style>
</head>
<body>
  <h2>Multi-Cat Annotation Review Tool (Class 0 = cat)</h2>
  <div class="bar">
    <button onclick="prevImg()">Prev</button>
    <button onclick="nextImg()">Next</button>
    <button class="good" onclick="markVerified()">Mark Verified</button>
    <button class="warn" onclick="markNegative()">Mark Negative (0 cats)</button>
    <button class="danger" onclick="clearLastBox()">Undo Last Box</button>
    <button class="primary" onclick="exportCoco()">Export verified annotations.json</button>
    <span id="counter"></span>
  </div>
  <canvas id="canvas"></canvas>
  <div class="meta" id="meta"></div>
  <p class="meta">Drag on image to draw a new cat box. Export saves a verified COCO JSON you can place at <code>annotations/annotations.json</code>.</p>
<script>
const ITEMS = {json.dumps(payload)};
let idx = 0, drawing = false, sx = 0, sy = 0, scale = 1;
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
let currentImg = new Image();

function render() {{
  if (!ITEMS.length) return;
  const item = ITEMS[idx];
  document.getElementById('counter').textContent = `${{idx + 1}} / ${{ITEMS.length}} | ID=${{item.id}} | Status=${{item.status}} | Cats=${{item.boxes.length}}`;
  document.getElementById('meta').textContent = item.file_name + ` (${{item.width}}x${{item.height}})`;
  currentImg = new Image();
  currentImg.onload = () => {{
    const maxW = 900;
    scale = Math.min(1, maxW / currentImg.width);
    canvas.width = Math.round(currentImg.width * scale);
    canvas.height = Math.round(currentImg.height * scale);
    redraw();
  }};
  currentImg.src = item.src;
}}

function redraw(previewBox=null) {{
  const item = ITEMS[idx];
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(currentImg, 0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 2;
  ctx.font = '13px sans-serif';
  item.boxes.forEach((b, i) => {{
    const [x, y, w, h] = b.bbox;
    ctx.strokeStyle = '#22c55e';
    ctx.strokeRect(x * scale, y * scale, w * scale, h * scale);
    ctx.fillStyle = '#22c55e';
    ctx.fillText(`cat #${{i+1}}`, x * scale + 3, Math.max(14, y * scale - 4));
  }});
  if (previewBox) {{
    ctx.strokeStyle = '#facc15';
    ctx.strokeRect(...previewBox);
  }}
}}

canvas.addEventListener('mousedown', e => {{
  const r = canvas.getBoundingClientRect();
  sx = e.clientX - r.left; sy = e.clientY - r.top; drawing = true;
}});
canvas.addEventListener('mousemove', e => {{
  if (!drawing) return;
  const r = canvas.getBoundingClientRect();
  const cx = e.clientX - r.left, cy = e.clientY - r.top;
  redraw([Math.min(sx, cx), Math.min(sy, cy), Math.abs(cx - sx), Math.abs(cy - sy)]);
}});
canvas.addEventListener('mouseup', e => {{
  if (!drawing) return;
  drawing = false;
  const r = canvas.getBoundingClientRect();
  const cx = e.clientX - r.left, cy = e.clientY - r.top;
  const x = Math.min(sx, cx) / scale, y = Math.min(sy, cy) / scale;
  const w = Math.abs(cx - sx) / scale, h = Math.abs(cy - sy) / scale;
  if (w > 4 && h > 4) {{
    ITEMS[idx].boxes.push({{ bbox: [Math.round(x*10)/10, Math.round(y*10)/10, Math.round(w*10)/10, Math.round(h*10)/10], score: 1.0, source: 'manual_review' }});
    ITEMS[idx].status = 'manual_corrected';
  }}
  redraw();
}});

function prevImg() {{ if (idx > 0) {{ idx--; render(); }} }}
function nextImg() {{ if (idx < ITEMS.length - 1) {{ idx++; render(); }} }}
function markVerified() {{ ITEMS[idx].status = ITEMS[idx].boxes.length ? 'verified' : 'verified_negative'; nextImg(); }}
function markNegative() {{ ITEMS[idx].boxes = []; ITEMS[idx].status = 'verified_negative'; nextImg(); }}
function clearLastBox() {{ ITEMS[idx].boxes.pop(); redraw(); }}

function exportCoco() {{
  const out = {{
    info: {{ description: 'Verified multi-cat COCO annotations', version: '1.0' }},
    licenses: [],
    categories: [{{ id: 0, name: 'cat', supercategory: 'animal' }}],
    images: [],
    annotations: []
  }};
  let annId = 1;
  for (const item of ITEMS) {{
    const n = item.boxes.length;
    const cat = n === 0 ? 'negative' : (n === 1 ? 'single_cat' : (n === 2 ? 'two_cats' : 'three_plus_cats'));
    out.images.push({{
      id: item.id, file_name: item.file_name, width: item.width, height: item.height,
      category_tag: cat, annotation_status: item.status
    }});
    for (const b of item.boxes) {{
      const [x, y, w, h] = b.bbox;
      out.annotations.push({{
        id: annId++, image_id: item.id, category_id: 0, category_name: 'cat',
        bbox: [x, y, w, h],
        normalized_bbox: [(x + w/2)/item.width, (y + h/2)/item.height, w/item.width, h/item.height],
        area: w * h, iscrowd: 0, status: 'verified', source: b.source || 'manual_review'
      }});
    }}
  }}
  const blob = new Blob([JSON.stringify(out, null, 2)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'annotations.json';
  a.click();
}}
render();
</script>
</body>
</html>"""
    output_html_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(html)
    return output_html_path


def os_relpath_safe(target: Path, start: Path) -> str:
    import os

    return os.path.relpath(str(target), str(start))


# ---------------------------------------------------------------------------
# Dataset Validation, Collision Analysis (Stride 4 vs 2), & Visualizations
# ---------------------------------------------------------------------------


def validate_dataset(
    cfg: Dict[str, Any],
    root: Path = PROJECT_ROOT,
) -> Dict[str, Any]:
    """Validate images, hashes, COCO annotations, normalized boxes, and consistency."""
    ann_path = resolve_project_path(cfg["paths"]["annotations_json"], root)
    sources_path = resolve_project_path(cfg["paths"]["sources_csv"], root)
    if not ann_path.exists():
        raise FileNotFoundError(f"Verified annotations file not found: {ann_path}")

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    img_by_id = {int(im["id"]): im for im in images}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    issues: List[str] = []
    invalid_boxes: List[Dict[str, Any]] = []
    box_areas_norm: List[float] = []

    for ann in annotations:
        iid = int(ann["image_id"])
        if iid not in img_by_id:
            issues.append(f"orphan_annotation_id_{ann.get('id')}_missing_image_{iid}")
            continue
        if int(ann.get("category_id", -1)) != 0:
            issues.append(f"invalid_category_id_{ann.get('category_id')}_ann_{ann.get('id')}")
            continue
        im = img_by_id[iid]
        w_img, h_img = int(im["width"]), int(im["height"])
        ok_px, reason_px = is_valid_coco_bbox(ann["bbox"], w_img, h_img)
        norm = coco_bbox_to_norm_cxcywh(ann["bbox"], w_img, h_img)
        ok_norm, reason_norm = is_valid_norm_box(norm)
        if not ok_px or not ok_norm:
            invalid_boxes.append(
                {
                    "annotation_id": ann.get("id"),
                    "image_id": iid,
                    "reason": reason_px if not ok_px else reason_norm,
                }
            )
            continue
        box_areas_norm.append(norm[2] * norm[3])
        anns_by_img[iid].append(ann)

    min_w = int(cfg["collection"]["min_width"])
    min_h = int(cfg["collection"]["min_height"])
    dataset_mode = str(cfg["collection"].get("dataset_mode", "multi_cat"))
    unreadable_images: List[int] = []
    dimension_mismatches: List[int] = []
    cat_counts = Counter()
    hash_records: List[Dict[str, Any]] = []
    widths: List[int] = []
    heights: List[int] = []

    for iid, im in img_by_id.items():
        img_file = resolve_project_path(im["file_name"], root)
        if not img_file.exists():
            unreadable_images.append(iid)
            issues.append(f"missing_image_file_{iid}:{im['file_name']}")
            continue
        raw = img_file.read_bytes()
        rgb, meta = validate_and_decode_image_bytes(raw, min_width=min_w, min_height=min_h)
        if rgb is None:
            unreadable_images.append(iid)
            issues.append(f"invalid_image_{iid}:{meta['reason']}")
            continue
        if meta["width"] != int(im["width"]) or meta["height"] != int(im["height"]):
            dimension_mismatches.append(iid)
            issues.append(
                f"dimension_mismatch_{iid}:json={im['width']}x{im['height']},disk={meta['width']}x{meta['height']}"
            )
        widths.append(meta["width"])
        heights.append(meta["height"])
        status = im.get("annotation_status", "")
        if status == "proposed":
            issues.append(f"unverified_proposal_status_for_image_{iid}")
        n_boxes = len(anns_by_img[iid])
        if dataset_mode == "single_cat_initial" and n_boxes > 1:
            issues.append(f"unexpected_multi_cat_in_single_cat_mode_{iid}:boxes={n_boxes}")
        if status == "verified_negative" and n_boxes != 0:
            issues.append(f"verified_negative_has_boxes_{iid}:boxes={n_boxes}")
        cat = derive_cat_count_category(n_boxes)
        cat_counts[cat] += 1
        hash_records.append(
            {
                "image_id": iid,
                "category": cat,
                "pixel_sha256": meta["pixel_sha256"],
                "phash": meta["phash"],
                "dhash": meta["dhash"],
            }
        )

    _, dup_summary = build_near_duplicate_clusters(
        hash_records,
        phash_threshold=int(cfg["collection"]["near_duplicate_phash_threshold"]),
        dhash_threshold=int(cfg["collection"]["near_duplicate_dhash_threshold"]),
    )

    pos_total = cat_counts["single_cat"] + cat_counts["two_cats"] + cat_counts["three_plus_cats"]
    neg_total = cat_counts["negative"]

    source_rows = _read_existing_sources(sources_path) if sources_path.exists() else []
    sources_count = len(source_rows)
    neg_subcat_counts = Counter(
        r.get("query_subcategory", "unspecified")
        for r in source_rows
        if r.get("validation_status") == "valid" and r.get("query_category") == "negative"
    )

    summary = {
        "dataset_mode": dataset_mode,
        "total_annotated_images": len(images),
        "positive_images": pos_total,
        "negative_images": neg_total,
        "negative_ratio_vs_positive": round(neg_total / max(pos_total, 1), 4),
        "category_counts": dict(cat_counts),
        "negative_subcategory_counts": dict(neg_subcat_counts),
        "total_cat_boxes": sum(len(v) for v in anns_by_img.values()),
        "dimension_stats": {
            "min_width": min(widths) if widths else 0,
            "max_width": max(widths) if widths else 0,
            "median_width": int(np.median(widths)) if widths else 0,
            "min_height": min(heights) if heights else 0,
            "max_height": max(heights) if heights else 0,
            "median_height": int(np.median(heights)) if heights else 0,
        },
        "box_area_norm_stats": {
            "min": round(float(min(box_areas_norm)), 6) if box_areas_norm else 0.0,
            "median": round(float(np.median(box_areas_norm)), 6) if box_areas_norm else 0.0,
            "max": round(float(max(box_areas_norm)), 6) if box_areas_norm else 0.0,
        },
        "unreadable_images": unreadable_images,
        "dimension_mismatches": dimension_mismatches,
        "invalid_boxes": invalid_boxes,
        "duplicate_analysis": dup_summary,
        "sources_csv_rows": sources_count,
        "issues": issues,
        "is_clean": len(issues) == 0 and len(invalid_boxes) == 0 and len(unreadable_images) == 0,
    }

    report_path = resolve_project_path(cfg["paths"]["reports_dir"], root) / "dataset_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    quality_report_path = (
        resolve_project_path(cfg["paths"]["reports_dir"], root) / "annotation_quality_report.json"
    )
    with open(quality_report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_images": len(images),
                "total_boxes": summary["total_cat_boxes"],
                "category_counts": summary["category_counts"],
                "invalid_boxes_count": len(invalid_boxes),
                "invalid_boxes": invalid_boxes,
                "issues": issues,
            },
            f,
            indent=2,
        )
    return summary


def letterbox_norm_center(
    cx_norm: float,
    cy_norm: float,
    orig_w: int,
    orig_h: int,
    target_size: int = 256,
) -> Tuple[float, float]:
    """Map original normalized (cx, cy) into letterboxed square [0, 1] space."""
    scale = min(target_size / float(orig_w), target_size / float(orig_h))
    new_w = orig_w * scale
    new_h = orig_h * scale
    pad_x = 0.5 * (target_size - new_w)
    pad_y = 0.5 * (target_size - new_h)
    lx = (cx_norm * orig_w * scale + pad_x) / float(target_size)
    ly = (cy_norm * orig_h * scale + pad_y) / float(target_size)
    return lx, ly


def analyze_center_collisions(
    cfg: Dict[str, Any],
    root: Path = PROJECT_ROOT,
    strides: Sequence[int] = (4, 2),
) -> Dict[str, Any]:
    """Compare grid center collisions at stride-4 (64x64) vs stride-2 (128x128)."""
    ann_path = resolve_project_path(cfg["paths"]["annotations_json"], root)
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    target_size = int(cfg["preprocessing"]["input_width"])
    img_by_id = {int(im["id"]): im for im in coco.get("images", [])}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)

    min_pair_dists_px: List[float] = []
    results_by_stride: Dict[str, Any] = {}

    for stride in strides:
        grid = target_size // int(stride)
        colliding_pairs = 0
        colliding_images: List[int] = []
        multi_cat_images = 0

        for iid, anns in anns_by_img.items():
            if len(anns) < 2:
                continue
            multi_cat_images += 1
            im = img_by_id[iid]
            w_img, h_img = int(im["width"]), int(im["height"])
            cells = []
            centers_px = []
            for ann in anns:
                cx, cy, _, _ = coco_bbox_to_norm_cxcywh(ann["bbox"], w_img, h_img)
                lx, ly = letterbox_norm_center(cx, cy, w_img, h_img, target_size=target_size)
                gx = min(grid - 1, max(0, int(math.floor(lx * grid))))
                gy = min(grid - 1, max(0, int(math.floor(ly * grid))))
                cells.append((gy, gx))
                centers_px.append((lx * target_size, ly * target_size))

            if stride == strides[0]:
                dists = [
                    math.hypot(centers_px[i][0] - centers_px[j][0], centers_px[i][1] - centers_px[j][1])
                    for i in range(len(centers_px))
                    for j in range(i + 1, len(centers_px))
                ]
                if dists:
                    min_pair_dists_px.append(min(dists))

            cell_counts = Counter(cells)
            img_collisions = sum(c - 1 for c in cell_counts.values() if c > 1)
            if img_collisions > 0:
                colliding_pairs += img_collisions
                colliding_images.append(iid)

        results_by_stride[f"stride_{stride}_{grid}x{grid}"] = {
            "stride": int(stride),
            "grid_size": grid,
            "cell_size_px": int(stride),
            "multi_cat_images": multi_cat_images,
            "colliding_instances": colliding_pairs,
            "colliding_images_count": len(colliding_images),
            "colliding_image_ids": colliding_images,
            "collision_rate_over_multi_cat": round(
                len(colliding_images) / max(multi_cat_images, 1), 4
            ),
        }

    report = {
        "input_size": target_size,
        "min_pairwise_center_distance_px_stats": {
            "count_multi_cat_images": len(min_pair_dists_px),
            "min": round(float(min(min_pair_dists_px)), 2) if min_pair_dists_px else None,
            "median": round(float(np.median(min_pair_dists_px)), 2) if min_pair_dists_px else None,
            "max": round(float(max(min_pair_dists_px)), 2) if min_pair_dists_px else None,
        },
        "stride_comparison": results_by_stride,
    }
    out_path = resolve_project_path(cfg["paths"]["reports_dir"], root) / "collision_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def render_annotation_visualizations(
    cfg: Dict[str, Any],
    root: Path = PROJECT_ROOT,
    max_grid_images: int = 12,
) -> Dict[str, Any]:
    """Save visual verification overlays showing GT boxes, IDs, and cat labels."""
    ann_path = resolve_project_path(cfg["paths"]["annotations_json"], root)
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)

    images = coco.get("images", [])
    vis_dir = resolve_project_path(cfg["paths"]["predictions_dir"], root) / "gt_visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Pick diverse samples (single, two, three_plus, negative)
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for im in images:
        cat = derive_cat_count_category(len(anns_by_img[int(im["id"])]))
        by_cat[cat].append(im)

    selected: List[Dict[str, Any]] = []
    for cat in ("single_cat", "two_cats", "three_plus_cats", "negative"):
        selected.extend(by_cat[cat][: max(1, max_grid_images // 4)])
    selected = selected[:max_grid_images]

    saved_individual: List[str] = []
    if selected:
        cols = min(4, len(selected))
        rows = math.ceil(len(selected) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows))
        axes_flat = np.array(axes).reshape(-1) if isinstance(axes, np.ndarray) else [axes]

        for ax in axes_flat:
            ax.axis("off")

        for idx, im in enumerate(selected):
            iid = int(im["id"])
            img_path = resolve_project_path(im["file_name"], root)
            with Image.open(img_path) as pil_im:
                arr = np.asarray(pil_im.convert("RGB"))
            ax = axes_flat[idx]
            ax.imshow(arr)
            boxes = anns_by_img[iid]
            for b_idx, ann in enumerate(boxes):
                x, y, w, h = ann["bbox"]
                rect = patches.Rectangle(
                    (x, y), w, h, linewidth=2, edgecolor="#22c55e", facecolor="none"
                )
                ax.add_patch(rect)
                ax.text(
                    x,
                    max(0, y - 4),
                    f"cat #{b_idx + 1}",
                    color="white",
                    fontsize=8,
                    bbox=dict(facecolor="#16a34a", alpha=0.8, pad=1.5, edgecolor="none"),
                )
            cat_lbl = derive_cat_count_category(len(boxes))
            ax.set_title(f"ID={iid} | {cat_lbl} ({len(boxes)})", fontsize=9)

            # Save individual visualization
            ind_fig, ind_ax = plt.subplots(1, 1, figsize=(6, 5))
            ind_ax.imshow(arr)
            for b_idx, ann in enumerate(boxes):
                x, y, w, h = ann["bbox"]
                ind_ax.add_patch(
                    patches.Rectangle((x, y), w, h, linewidth=2, edgecolor="#22c55e", facecolor="none")
                )
                ind_ax.text(
                    x,
                    max(0, y - 4),
                    f"cat #{b_idx + 1}",
                    color="white",
                    fontsize=9,
                    bbox=dict(facecolor="#16a34a", alpha=0.85, pad=2, edgecolor="none"),
                )
            ind_ax.set_title(f"Image ID {iid} | {cat_lbl} | cats={len(boxes)}")
            ind_ax.axis("off")
            ind_out = vis_dir / f"gt_img_{iid:05d}.png"
            ind_fig.tight_layout()
            ind_fig.savefig(ind_out, dpi=120)
            plt.close(ind_fig)
            saved_individual.append(to_portable_rel_path(ind_out, root))

        grid_out = resolve_project_path(cfg["paths"]["plots_dir"], root) / "annotation_verification_grid.png"
        grid_out.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(grid_out, dpi=150)
        plt.close(fig)
        grid_rel = to_portable_rel_path(grid_out, root)
    else:
        grid_rel = ""

    return {"grid_path": grid_rel, "individual_paths": saved_individual}


# ---------------------------------------------------------------------------
# Stratified, Cluster-Aware Train / Val / Test Split
# ---------------------------------------------------------------------------


def create_stratified_cluster_splits(
    cfg: Dict[str, Any],
    root: Path = PROJECT_ROOT,
) -> Dict[str, Any]:
    """Split dataset 70/15/15 while keeping near-duplicate clusters together."""
    ann_path = resolve_project_path(cfg["paths"]["annotations_json"], root)
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    seed = int(cfg["project"]["seed"])
    rng = random.Random(seed)
    ratios = {
        "train": float(cfg["splits"]["train_ratio"]),
        "val": float(cfg["splits"]["val_ratio"]),
        "test": float(cfg["splits"]["test_ratio"]),
    }

    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)

    records: List[Dict[str, Any]] = []
    min_w = int(cfg["collection"]["min_width"])
    min_h = int(cfg["collection"]["min_height"])
    for im in coco.get("images", []):
        iid = int(im["id"])
        img_file = resolve_project_path(im["file_name"], root)
        rgb, meta = validate_and_decode_image_bytes(
            img_file.read_bytes(), min_width=min_w, min_height=min_h
        )
        if rgb is None:
            raise ValueError(f"Cannot split invalid image {iid}: {meta['reason']}")
        cat = derive_cat_count_category(len(anns_by_img[iid]))
        records.append(
            {
                "image_id": iid,
                "file_name": im["file_name"],
                "width": int(im["width"]),
                "height": int(im["height"]),
                "category": cat,
                "num_cats": len(anns_by_img[iid]),
                "pixel_sha256": meta["pixel_sha256"],
                "phash": meta["phash"],
                "dhash": meta["dhash"],
            }
        )

    img_to_cluster, dup_summary = build_near_duplicate_clusters(
        records,
        phash_threshold=int(cfg["collection"]["near_duplicate_phash_threshold"]),
        dhash_threshold=int(cfg["collection"]["near_duplicate_dhash_threshold"]),
    )

    clusters: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        cid = img_to_cluster[rec["image_id"]]
        rec["cluster_id"] = cid
        clusters[cid].append(rec)

    # Group clusters by dominant category for stratified cluster assignment
    buckets: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = defaultdict(list)
    for cid, members in sorted(clusters.items()):
        dom_cat = Counter(m["category"] for m in members).most_common(1)[0][0]
        buckets[dom_cat].append((cid, members))

    split_records: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_clusters: Dict[str, set] = {"train": set(), "val": set(), "test": set()}

    for cat, cluster_list in sorted(buckets.items()):
        rng.shuffle(cluster_list)
        total_cat_imgs = sum(len(members) for _, members in cluster_list)
        targets_cat = {
            s: ratios[s] * total_cat_imgs for s in ("train", "val", "test")
        }
        current_cat = {"train": 0, "val": 0, "test": 0}

        for cid, members in cluster_list:
            # Assign to split with largest relative deficit
            best_split = max(
                ("train", "val", "test"),
                key=lambda s: (targets_cat[s] - current_cat[s], ratios[s]),
            )
            split_records[best_split].extend(members)
            split_clusters[best_split].add(cid)
            current_cat[best_split] += len(members)

    # Assert zero cluster or exact-hash leakage across splits
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap_c = split_clusters[a] & split_clusters[b]
        assert not overlap_c, f"Cluster leakage between {a} and {b}: {overlap_c}"
        hashes_a = {r["pixel_sha256"] for r in split_records[a]}
        hashes_b = {r["pixel_sha256"] for r in split_records[b]}
        assert not (hashes_a & hashes_b), f"Exact hash leakage between {a} and {b}"

    splits_dir = resolve_project_path(cfg["paths"]["splits_dir"], root)
    splits_dir.mkdir(parents=True, exist_ok=True)

    split_stats = {}
    for split_name, recs in split_records.items():
        cat_dist = Counter(r["category"] for r in recs)
        split_stats[split_name] = {
            "num_images": len(recs),
            "num_clusters": len(split_clusters[split_name]),
            "num_cats_total": sum(r["num_cats"] for r in recs),
            "category_counts": dict(cat_dist),
        }
        split_payload = {
            "split": split_name,
            "seed": seed,
            "images": [
                {
                    "image_id": r["image_id"],
                    "file_name": r["file_name"],
                    "category": r["category"],
                    "num_cats": r["num_cats"],
                    "cluster_id": r["cluster_id"],
                }
                for r in sorted(recs, key=lambda x: x["image_id"])
            ],
        }
        with open(splits_dir / f"{split_name}.json", "w", encoding="utf-8") as f:
            json.dump(split_payload, f, indent=2)

    master = {
        "seed": seed,
        "ratios": ratios,
        "zero_leakage_verified": True,
        "duplicate_summary": dup_summary,
        "splits": split_stats,
    }
    with open(splits_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    return master


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2: Multi-cat image collection, annotation, validation & splitting."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    sub = parser.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Collect images from Wikimedia Commons & Openverse.")
    p_col.add_argument("--single", type=int, default=None)
    p_col.add_argument("--two", type=int, default=None)
    p_col.add_argument("--three-plus", type=int, default=None)
    p_col.add_argument("--negative", type=int, default=None)
    p_col.add_argument("--playwright", action="store_true")

    p_prop = sub.add_parser("propose", help="Generate separated proposals.json.")
    p_prop.add_argument("--no-dino", action="store_true", help="Create empty proposal scaffold only.")

    sub.add_parser("review-html", help="Generate HTML visual annotation reviewer.")
    sub.add_parser("validate", help="Validate dataset, boxes, duplicates & quality reports.")
    sub.add_parser("collisions", help="Analyze stride-4 vs stride-2 center collisions.")
    sub.add_parser("visualize", help="Render GT annotation verification grids.")
    sub.add_parser("split", help="Generate zero-leakage stratified train/val/test splits.")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "collect":
        overrides = {}
        if args.single is not None:
            overrides["single_cat"] = args.single
        if args.two is not None:
            overrides["two_cats"] = args.two
        if args.three_plus is not None:
            overrides["three_plus_cats"] = args.three_plus
        if args.negative is not None:
            overrides["negative"] = args.negative
        res = collect_images(cfg, max_per_category=overrides or None, use_playwright=args.playwright)
        print(json.dumps(res, indent=2))
    elif args.command == "propose":
        res = generate_proposals_from_sources(cfg, use_grounding_dino=not args.no_dino)
        print(json.dumps(res, indent=2))
    elif args.command == "review-html":
        prop = resolve_project_path(cfg["paths"]["proposals_json"])
        ann = resolve_project_path(cfg["paths"]["annotations_json"])
        src = ann if ann.exists() else prop
        out = resolve_project_path(cfg["paths"]["reports_dir"]) / "annotation_review.html"
        generate_annotation_review_html(src, out)
        print(f"Review UI written to: {out}")
    elif args.command == "validate":
        print(json.dumps(validate_dataset(cfg), indent=2))
    elif args.command == "collisions":
        print(json.dumps(analyze_center_collisions(cfg), indent=2))
    elif args.command == "visualize":
        print(json.dumps(render_annotation_visualizations(cfg), indent=2))
    elif args.command == "split":
        print(json.dumps(create_stratified_cluster_splits(cfg), indent=2))


if __name__ == "__main__":
    main()
