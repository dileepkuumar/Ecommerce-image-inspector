"""Classical foreground (product) / background segmentation.

Methods
-------
``border`` (default)  Background-colour model from the image border, CIELAB
                      colour-distance map, Otsu threshold, morphology,
                      hole filling and connected-component filtering.
``otsu``              Baseline: Otsu threshold on the grey image, assuming a
                      product darker than a light background.
``grabcut``           Optional refinement: OpenCV GrabCut initialised from the
                      ``border`` result. Slower (~0.3-1 s per image).

Limitations: all three assume a reasonably uniform background that dominates
the image border. They can fail on cluttered or textured backgrounds, on
products whose colour matches the background (white product on white), and
on products that fill or touch most of the border.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from config import DEFAULT_CONFIG, InspectionConfig

SEGMENTATION_METHODS = ("border", "otsu", "grabcut")


@dataclass
class SegmentationResult:
    mask: np.ndarray                  # uint8, 255 = product
    method: str
    success: bool
    message: str
    threshold: float = 0.0
    bbox: tuple[int, int, int, int] | None = None   # x, y, w, h
    contours: list = field(default_factory=list)
    n_components: int = 0
    component_areas: list[int] = field(default_factory=list)
    foreground_ratio: float = 0.0
    centroid: tuple[float, float] | None = None
    background_color_lab: tuple[float, float, float] | None = None
    stages: dict[str, np.ndarray] = field(default_factory=dict)


def _odd(value: float, minimum: int = 3) -> int:
    k = max(int(round(value)), minimum)
    return k if k % 2 == 1 else k + 1


def border_pixels(img: np.ndarray, width: int) -> np.ndarray:
    channels = img.shape[2] if img.ndim == 3 else 1
    parts = [img[:width], img[-width:], img[:, :width], img[:, -width:]]
    return np.concatenate([p.reshape(-1, channels) for p in parts], axis=0)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes by drawing every external contour filled."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def morphological_cleanup(raw: np.ndarray, side: int) -> dict[str, np.ndarray]:
    """Erosion/dilation based clean-up; returns every intermediate stage."""
    k_open = _odd(side * 0.006, 3)
    k_close = _odd(side * 0.02, 5)
    se_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    eroded = cv2.erode(raw, se_open)
    opened = cv2.dilate(eroded, se_open)          # opening = erosion then dilation
    dilated = cv2.dilate(opened, se_close)
    closed = cv2.erode(dilated, se_close)         # closing = dilation then erosion
    filled = fill_holes(closed)
    return {"Eroded": eroded, "Opened": opened, "Closed": closed, "Holes filled": filled}


def _finalize(mask: np.ndarray, method: str, threshold: float, stages: dict,
              cfg: InspectionConfig, bg_lab=None) -> SegmentationResult:
    h, w = mask.shape
    total = h * w
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= cfg.seg_min_component_ratio * total]
    final = np.where(np.isin(labels, keep), 255, 0).astype(np.uint8) if keep else np.zeros_like(mask)
    stages["Final mask"] = final
    areas = sorted((int(stats[i, cv2.CC_STAT_AREA]) for i in keep), reverse=True)
    fg_ratio = float(np.count_nonzero(final)) / total

    if not keep:
        return SegmentationResult(final, method, False, "No product region found (image may be blank, or the "
                                  "product matches the background colour).", threshold, stages=stages,
                                  background_color_lab=bg_lab)
    xs = [stats[i, cv2.CC_STAT_LEFT] for i in keep]
    ys = [stats[i, cv2.CC_STAT_TOP] for i in keep]
    xe = [stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in keep]
    ye = [stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in keep]
    bbox = (int(min(xs)), int(min(ys)), int(max(xe) - min(xs)), int(max(ye) - min(ys)))
    m = cv2.moments(final, binaryImage=True)
    centroid = (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] > 0 else None
    contours, _ = cv2.findContours(final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    success, message = True, "Segmentation completed."
    if fg_ratio > 0.97:
        success, message = False, ("Foreground covers almost the whole image; the background model is "
                                   "unreliable (cluttered background or product filling the frame).")
    return SegmentationResult(final, method, success, message, threshold, bbox, list(contours),
                              len(keep), areas, fg_ratio, centroid, bg_lab, stages)


def segment_border_model(rgb: np.ndarray, cfg: InspectionConfig = DEFAULT_CONFIG) -> SegmentationResult:
    h, w = rgb.shape[:2]
    side = min(h, w)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    strip = max(2, int(0.03 * side))
    bg = np.median(border_pixels(lab, strip), axis=0)
    diff = lab - bg
    diff[..., 0] *= 100.0 / 255.0          # OpenCV stores L* scaled to 0-255
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    k = _odd(side * 0.01, 5)
    dist = cv2.GaussianBlur(dist, (k, k), 0)
    dmax = float(dist.max())
    if dmax < 1e-6:
        empty = np.zeros((h, w), np.uint8)
        return _finalize(empty, "border", 0.0, {"Colour distance": empty}, cfg, tuple(bg))
    dist_u8 = np.clip(dist * (255.0 / dmax), 0, 255).astype(np.uint8)
    otsu_t, _ = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(otsu_t * dmax / 255.0, cfg.seg_min_delta_e)
    raw = (dist > t).astype(np.uint8) * 255
    stages = {"Colour distance": dist_u8, "Threshold": raw}
    stages.update(morphological_cleanup(raw, side))
    return _finalize(stages["Holes filled"], "border", float(t), stages, cfg, tuple(float(x) for x in bg))


def segment_otsu(rgb: np.ndarray, cfg: InspectionConfig = DEFAULT_CONFIG) -> SegmentationResult:
    h, w = rgb.shape[:2]
    side = min(h, w)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    t, raw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    stages = {"Grey (blurred)": blur, "Threshold": raw}
    stages.update(morphological_cleanup(raw, side))
    return _finalize(stages["Holes filled"], "otsu", float(t), stages, cfg)


def segment_grabcut(rgb: np.ndarray, cfg: InspectionConfig = DEFAULT_CONFIG,
                    iterations: int = 3, work_side: int = 320) -> SegmentationResult:
    h, w = rgb.shape[:2]
    init = segment_border_model(rgb, cfg)
    scale = min(1.0, work_side / max(h, w))
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    gc_mask = np.full((sh, sw), cv2.GC_BGD, np.uint8)
    if init.bbox is not None and init.success:
        x, y, bw, bh = init.bbox
        pad = 0.05
        x0 = max(0, int((x - pad * w) * scale)); y0 = max(0, int((y - pad * h) * scale))
        x1 = min(sw - 1, int((x + bw + pad * w) * scale)); y1 = min(sh - 1, int((y + bh + pad * h) * scale))
        gc_mask[y0:y1, x0:x1] = cv2.GC_PR_BGD
        init_small = cv2.resize(init.mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        gc_mask[(init_small > 0)] = cv2.GC_PR_FGD
    else:
        m = int(0.05 * min(sh, sw))
        gc_mask[m:sh - m, m:sw - m] = cv2.GC_PR_FGD
    if not np.any(gc_mask == cv2.GC_PR_FGD):
        return init
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), gc_mask, None, bgd, fgd, iterations,
                    cv2.GC_INIT_WITH_MASK)
    except cv2.error as exc:
        init.message = f"GrabCut failed ({exc}); returned border-model mask instead."
        return init
    small_fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    full = cv2.resize(small_fg, (w, h), interpolation=cv2.INTER_NEAREST)
    stages = {"Initial (border model)": init.mask, "GrabCut": full}
    cleaned = morphological_cleanup(full, min(h, w))
    stages.update(cleaned)
    return _finalize(cleaned["Holes filled"], "grabcut", init.threshold, stages, cfg, init.background_color_lab)


def segment_product(rgb: np.ndarray, method: str = "border",
                    cfg: InspectionConfig = DEFAULT_CONFIG) -> SegmentationResult:
    if method == "border":
        return segment_border_model(rgb, cfg)
    if method == "otsu":
        return segment_otsu(rgb, cfg)
    if method == "grabcut":
        return segment_grabcut(rgb, cfg)
    raise ValueError(f"Unknown segmentation method '{method}'. Choose from {SEGMENTATION_METHODS}.")


# ------------------------------------------------------------------ metrics
def iou(pred: np.ndarray, truth: np.ndarray) -> float:
    p, t = pred > 0, truth > 0
    union = np.logical_or(p, t).sum()
    return float(np.logical_and(p, t).sum() / union) if union else 1.0


def dice(pred: np.ndarray, truth: np.ndarray) -> float:
    p, t = pred > 0, truth > 0
    denom = p.sum() + t.sum()
    return float(2 * np.logical_and(p, t).sum() / denom) if denom else 1.0


def draw_segmentation_overlay(rgb: np.ndarray, seg: SegmentationResult) -> np.ndarray:
    """Tinted mask, contours and bounding box with centre marks."""
    out = rgb.copy()
    tint = np.zeros_like(out)
    tint[..., 1] = 255
    m = seg.mask > 0
    out[m] = (0.65 * out[m] + 0.35 * tint[m]).astype(np.uint8)
    cv2.drawContours(out, seg.contours, -1, (255, 0, 0), 2)
    h, w = out.shape[:2]
    cv2.drawMarker(out, (w // 2, h // 2), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    if seg.bbox is not None:
        x, y, bw, bh = seg.bbox
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (255, 140, 0), 2)
        cv2.drawMarker(out, (x + bw // 2, y + bh // 2), (255, 140, 0), cv2.MARKER_TILTED_CROSS, 18, 2)
    return out
