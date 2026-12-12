"""Background compliance and product-positioning analysis."""
from __future__ import annotations

import cv2
import numpy as np

from config import DEFAULT_CONFIG, InspectionConfig
from modules.segmentation import SegmentationResult, border_pixels


def background_mask(seg: SegmentationResult) -> np.ndarray:
    """Background = NOT (foreground dilated a little), to skip the anti-aliased product edge/shadow."""
    h, w = seg.mask.shape
    k = max(3, int(0.02 * min(h, w)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(seg.mask, se) == 0


def analyze_background(rgb: np.ndarray, seg: SegmentationResult,
                       cfg: InspectionConfig = DEFAULT_CONFIG) -> dict[str, float]:
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg = background_mask(seg)
    used_border_fallback = 0.0
    if bg.sum() < 0.01 * h * w:
        # Segmentation claimed (almost) everything: fall back to a border strip.
        strip = max(2, int(0.05 * min(h, w)))
        bg = np.zeros((h, w), bool)
        bg[:strip], bg[-strip:], bg[:, :strip], bg[:, -strip:] = True, True, True, True
        used_border_fallback = 1.0

    s, v = hsv[..., 1][bg].astype(np.float64), hsv[..., 2][bg].astype(np.float64)
    white = (v >= cfg.bg_white_value_min) & (s <= cfg.bg_white_sat_max)
    edges = cv2.Canny(gray, 50, 150) > 0
    border = border_pixels(rgb, max(2, int(0.03 * min(h, w)))).astype(np.float64)
    fg = seg.mask > 0
    fg_sat = float(hsv[..., 1][fg].mean()) if fg.sum() > 50 else float(hsv[..., 1].mean())
    return {
        "fg_saturation_mean": fg_sat,
        "bg_white_ratio": float(white.mean()),
        "bg_neutral_ratio": float(np.mean(s <= cfg.bg_white_sat_max)),
        "bg_mean_brightness": float(v.mean()),
        "bg_saturation_mean": float(s.mean()),
        "bg_std": float(gray[bg].std()),
        "bg_edge_density": float(edges[bg].mean()),
        "bg_border_std": float(border.std(axis=0).mean()),
        "bg_fraction": float(bg.mean()),
        "bg_used_border_fallback": used_border_fallback,
    }


def analyze_positioning(seg: SegmentationResult, shape: tuple[int, int],
                        cfg: InspectionConfig = DEFAULT_CONFIG) -> dict[str, float]:
    h, w = shape[:2]
    if seg.bbox is None:
        return {"fill_ratio": 0.0, "fg_ratio": 0.0, "center_offset": 1.0, "min_margin": 0.0,
                "sides_touching": 4.0, "n_components": 0.0, "secondary_area_ratio": 0.0,
                "seg_success": 0.0}
    x, y, bw, bh = seg.bbox
    cx, cy = x + bw / 2.0, y + bh / 2.0
    margins = [x / w, y / h, (w - x - bw) / w, (h - y - bh) / h]
    areas = seg.component_areas
    secondary = (sum(areas[1:]) / areas[0]) if len(areas) > 1 and areas[0] > 0 else 0.0
    return {
        "fill_ratio": float(bw * bh) / (w * h),
        "fg_ratio": seg.foreground_ratio,
        "center_offset": float(np.hypot((cx - w / 2) / w, (cy - h / 2) / h)),
        "min_margin": float(min(margins)),
        "sides_touching": float(sum(m < cfg.min_margin_ratio for m in margins)),
        "n_components": float(seg.n_components),
        "secondary_area_ratio": float(secondary),
        "seg_success": float(seg.success),
    }
