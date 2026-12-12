"""Turn one image into an interpretable feature vector.

The same features feed the rule-based baseline, the quality score and the
machine-learning classifiers, so the comparison between them is fair.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import DEFAULT_CONFIG, InspectionConfig
from modules.background_analysis import analyze_background, analyze_positioning
from modules.image_loader import ensure_rgb_array
from modules.preprocessing import resize_keep_aspect
from modules.quality_metrics import compute_quality_metrics
from modules.segmentation import SegmentationResult, segment_product

FEATURE_NAMES = [
    # resolution / integrity
    "width", "height", "min_side", "megapixels", "aspect_ratio",
    # sharpness
    "sharpness_tile", "sharpness_normalized", "sharpness_laplacian_global", "sharpness_tenengrad", "edge_density",
    # brightness / contrast
    "brightness_mean", "contrast_std", "dynamic_range", "fg_brightness_mean", "fg_contrast_std",
    "fg_dark_clip_fraction", "fg_bright_clip_fraction",
    # noise
    "noise_sigma", "noise_sigma_wavelet", "impulse_noise_ratio",
    # background
    "bg_white_ratio", "bg_neutral_ratio", "bg_mean_brightness", "bg_saturation_mean", "bg_std",
    "bg_edge_density", "bg_border_std", "fg_saturation_mean",
    # positioning
    "fill_ratio", "fg_ratio", "center_offset", "min_margin", "sides_touching", "n_components",
    "secondary_area_ratio", "seg_success",
]


@dataclass
class AnalysisResult:
    original_hw: tuple[int, int]
    analysis_rgb: np.ndarray
    scale: float
    segmentation: SegmentationResult
    quality: dict[str, float]
    background: dict[str, float]
    positioning: dict[str, float]
    features: dict[str, float]
    timings_ms: dict[str, float] = field(default_factory=dict)

    def feature_vector(self) -> np.ndarray:
        return features_to_vector(self.features)


def analyze_image(rgb: np.ndarray, cfg: InspectionConfig = DEFAULT_CONFIG,
                  seg_method: str = "border") -> AnalysisResult:
    rgb = ensure_rgb_array(rgb)
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    analysis, scale = resize_keep_aspect(rgb, cfg.analysis_max_side)
    timings["preprocess"] = (time.perf_counter() - t0) * 1000

    t = time.perf_counter()
    seg = segment_product(analysis, seg_method, cfg)
    timings["segmentation"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    quality = compute_quality_metrics(analysis, rgb.shape[:2], seg.mask if seg.success else None, cfg)
    timings["quality_metrics"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    background = analyze_background(analysis, seg, cfg)
    positioning = analyze_positioning(seg, analysis.shape, cfg)
    timings["background_positioning"] = (time.perf_counter() - t) * 1000

    merged = {**quality, **background, **positioning}
    features = {name: float(merged[name]) for name in FEATURE_NAMES}
    timings["total"] = (time.perf_counter() - t0) * 1000
    return AnalysisResult(rgb.shape[:2], analysis, scale, seg, quality, background, positioning,
                          features, timings)


def features_to_vector(features: dict[str, float]) -> np.ndarray:
    missing = [n for n in FEATURE_NAMES if n not in features]
    if missing:
        raise KeyError(f"Feature dict is missing: {missing}")
    return np.array([features[n] for n in FEATURE_NAMES], dtype=np.float64)


def features_to_frame(features: dict[str, float] | list[dict[str, float]]) -> pd.DataFrame:
    rows = [features] if isinstance(features, dict) else features
    return pd.DataFrame(rows)[FEATURE_NAMES]


def _features_for_file(args: tuple[str, str, InspectionConfig]) -> dict:
    from modules.image_loader import ImageLoadError, load_image_path
    image_id, path, cfg = args
    try:
        rgb = load_image_path(path).rgb
    except ImageLoadError as exc:
        return {"image_id": image_id, "error": str(exc)}
    result = analyze_image(rgb, cfg)
    return {"image_id": image_id, "error": "", "feature_ms": result.timings_ms["total"], **result.features}


def extract_dataset_features(df: pd.DataFrame, base_dir, cfg: InspectionConfig = DEFAULT_CONFIG,
                             workers: int | None = None) -> pd.DataFrame:
    """Extract features for every row of a labels table (``image_id``, ``filepath``).

    Runs in parallel processes. Files that fail to load are reported in the
    ``error`` column instead of being silently dropped.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    base_dir = Path(base_dir)
    jobs = [(r.image_id, str(base_dir / r.filepath), cfg) for r in df.itertuples()]
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    if workers == 1:
        rows = [_features_for_file(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_features_for_file, jobs, chunksize=8))
    return pd.DataFrame(rows)
