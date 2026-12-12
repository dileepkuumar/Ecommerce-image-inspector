"""Defect checks, interpretable 0-100 quality score and recommendations.

The score is a CONFIGURABLE PROJECT-SPECIFIC score, not a validated
marketplace score. Each metric is mapped to 0-100 with a piecewise-linear
curve where 50 means "exactly at the configured threshold"; the overall score
is the weighted mean of the metric scores (weights in ``config.py``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from config import DEFAULT_CONFIG, GOOD, InspectionConfig

CATEGORY_TO_LABEL = {
    "resolution": "Low Resolution",
    "noise": "Excessive Noise",
    "sharpness": "Poor Sharpness",
    "lighting": "Poor Lighting",
    "background": "Background Issue",
    "positioning": "Poor Positioning",
}
# Order used by the rule-based classifier when several defects are present:
# reliable metadata first, then defects that corrupt later measurements.
RULE_PRIORITY = ["resolution", "noise", "sharpness", "lighting", "background", "positioning"]

RECOMMENDATIONS = {
    "low_resolution": "Re-shoot or export at a higher resolution; upscaling cannot add missing detail.",
    "invalid_size": "The file is too small to inspect; upload the original image.",
    "aspect_ratio": "Crop to a near-square frame (e.g. 1:1 or 4:5).",
    "blank_image": "The image is a flat colour; check the export or camera.",
    "excessive_noise": "Use more light and a lower ISO, or apply denoising before upload.",
    "impulse_noise": "Remove salt-and-pepper pixels (median filter) or re-capture the image.",
    "blur": "Refocus, use a tripod or faster shutter speed; sharpening only helps mild blur.",
    "underexposed": "Increase lighting or exposure; avoid dark, muddy product colours.",
    "overexposed": "Reduce exposure or the light intensity; detail is being clipped to white.",
    "low_contrast": "Increase contrast (CLAHE/levels) or improve the lighting setup.",
    "non_white_background": "Place the product on a plain white/neutral backdrop or remove the background.",
    "cluttered_background": "Remove props and clutter; keep only the product in frame.",
    "textured_background": "Use a smooth, evenly lit backdrop without texture or gradients.",
    "product_too_small": "Move closer or crop so the product fills more of the frame.",
    "product_too_large": "Zoom out slightly so the whole product fits with a small margin.",
    "off_centre": "Centre the product in the frame.",
    "cropped": "Leave a margin on every side; part of the product is cut off by the frame edge.",
    "multiple_regions": "Check for extra objects or reflections separate from the product.",
    "segmentation_failed": "The product could not be separated from the background; use a plain backdrop.",
}


@dataclass
class Defect:
    code: str
    category: str
    severity: str            # "critical", "major" or "minor"
    message: str
    value: float | None = None
    threshold: float | None = None

    @property
    def recommendation(self) -> str:
        return RECOMMENDATIONS.get(self.code, "")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["recommendation"] = self.recommendation
        return d


@dataclass
class QualityReport:
    overall_score: float
    metric_scores: dict[str, float]
    defects: list[Defect]
    status: str              # "PASS" or "FAIL"
    rule_label: str
    reasons: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "overall_score": round(self.overall_score, 1),
            "status": self.status,
            "rule_label": self.rule_label,
            "metric_scores": {k: round(v, 1) for k, v in self.metric_scores.items()},
            "defects": [d.to_dict() for d in self.defects],
            "reasons": self.reasons,
            "recommendations": self.recommendations,
        }


# ------------------------------------------------------------ score curves
def score_higher_better(value: float, threshold: float, good: float) -> float:
    """0 at 0, 50 at ``threshold``, 100 at ``good`` and above."""
    if value >= good:
        return 100.0
    if value >= threshold:
        return 50.0 + 50.0 * (value - threshold) / max(good - threshold, 1e-9)
    return max(0.0, 50.0 * value / max(threshold, 1e-9))


def score_lower_better(value: float, threshold: float, bad: float) -> float:
    """100 up to threshold/2, 50 at ``threshold``, 0 at ``bad`` and above."""
    half = threshold / 2.0
    if value <= half:
        return 100.0
    if value <= threshold:
        return 100.0 - 50.0 * (value - half) / max(threshold - half, 1e-9)
    if value >= bad:
        return 0.0
    return 50.0 - 50.0 * (value - threshold) / max(bad - threshold, 1e-9)


def score_upper_limit(value: float, threshold: float, bad: float, soft: float) -> float:
    """100 up to ``threshold - soft``, 50 at ``threshold``, 0 at ``bad`` (for "not too high" limits)."""
    if value <= threshold - soft:
        return 100.0
    if value <= threshold:
        return 100.0 - 50.0 * (value - (threshold - soft)) / max(soft, 1e-9)
    if value >= bad:
        return 0.0
    return 50.0 - 50.0 * (value - threshold) / max(bad - threshold, 1e-9)


def metric_scores(f: dict[str, float], cfg: InspectionConfig = DEFAULT_CONFIG) -> dict[str, float]:
    under = max(score_higher_better(f["brightness_mean"], cfg.underexposed_global_mean, cfg.underexposed_global_mean + 50),
                score_higher_better(f["fg_brightness_mean"], cfg.underexposed_fg_mean, 2 * cfg.underexposed_fg_mean))
    over = min(score_upper_limit(f["fg_brightness_mean"], cfg.max_fg_brightness, 252.0, soft=30.0),
               score_lower_better(f["fg_bright_clip_fraction"], cfg.max_bright_clip_fraction, 0.8),
               score_lower_better(f["fg_dark_clip_fraction"], cfg.max_dark_clip_fraction, 0.9))
    fill = f["fill_ratio"]
    if fill < cfg.min_fill_ratio:
        fill_score = score_higher_better(fill, cfg.min_fill_ratio, 2 * cfg.min_fill_ratio)
    elif fill > cfg.max_fill_ratio:
        fill_score = score_upper_limit(fill, cfg.max_fill_ratio, 1.0, soft=0.1)
    else:
        fill_score = 100.0
    touching = f["sides_touching"]
    touch_score = 100.0 if touching == 0 else max(0.0, 45.0 - 15.0 * (touching - 1))
    position = min(fill_score, touch_score,
                   score_lower_better(f["center_offset"], cfg.max_center_offset, 0.4))
    if f["seg_success"] < 0.5:
        position = min(position, 40.0)
    return {
        "sharpness": score_higher_better(f["sharpness_normalized"], cfg.min_sharpness_norm, cfg.good_sharpness_norm),
        "brightness": min(under, over),
        "contrast": min(score_higher_better(f["contrast_std"], cfg.min_contrast_std, 2.2 * cfg.min_contrast_std),
                        score_higher_better(f["dynamic_range"], cfg.min_dynamic_range, 2 * cfg.min_dynamic_range)),
        "noise": min(score_lower_better(f["noise_sigma"], cfg.max_noise_sigma, cfg.bad_noise_sigma),
                     score_lower_better(f["impulse_noise_ratio"], cfg.max_impulse_ratio, 10 * cfg.max_impulse_ratio)),
        "resolution": score_higher_better(f["min_side"], min(cfg.min_width, cfg.min_height), cfg.good_side),
        "background": min(score_higher_better(f["bg_white_ratio"], cfg.min_bg_white_ratio, 0.97),
                          score_lower_better(f["bg_edge_density"], cfg.max_bg_edge_density, 5 * cfg.max_bg_edge_density),
                          score_lower_better(f["bg_std"], cfg.max_bg_std, 2 * cfg.max_bg_std)),
        "positioning": position,
    }


def overall_score(scores: dict[str, float], cfg: InspectionConfig = DEFAULT_CONFIG) -> float:
    total_w = sum(cfg.weights.get(k, 0.0) for k in scores)
    if total_w <= 0:
        raise ValueError("Score weights must sum to a positive number.")
    return float(sum(scores[k] * cfg.weights.get(k, 0.0) for k in scores) / total_w)


# ------------------------------------------------------------ defect checks
def detect_defects(f: dict[str, float], cfg: InspectionConfig = DEFAULT_CONFIG) -> list[Defect]:
    d: list[Defect] = []
    min_req = min(cfg.min_width, cfg.min_height)
    if f["width"] < cfg.min_width or f["height"] < cfg.min_height:
        d.append(Defect("low_resolution", "resolution", "major",
                        f"Resolution {int(f['width'])}x{int(f['height'])} px is below the configured "
                        f"minimum {cfg.min_width}x{cfg.min_height} px.", f["min_side"], min_req))
    if f["noise_sigma"] > cfg.max_noise_sigma:
        d.append(Defect("excessive_noise", "noise", "major",
                        f"Estimated noise sigma {f['noise_sigma']:.2f} exceeds {cfg.max_noise_sigma}.",
                        f["noise_sigma"], cfg.max_noise_sigma))
    if f["impulse_noise_ratio"] > cfg.max_impulse_ratio:
        d.append(Defect("impulse_noise", "noise", "major",
                        f"{100 * f['impulse_noise_ratio']:.2f}% of pixels look like salt-and-pepper noise.",
                        f["impulse_noise_ratio"], cfg.max_impulse_ratio))
    if f["sharpness_normalized"] < cfg.min_sharpness_norm:
        d.append(Defect("blur", "sharpness", "major",
                        f"Normalised sharpness {f['sharpness_normalized']:.3f} is below {cfg.min_sharpness_norm} "
                        "(image looks blurred).", f["sharpness_normalized"], cfg.min_sharpness_norm))
    # Lighting faults change the whole frame but keep a white backdrop neutral (low
    # saturation); a saturated background is a background fault, not a lighting one.
    neutral_bg = f["bg_saturation_mean"] < cfg.neutral_bg_max_saturation
    if (neutral_bg and f["brightness_mean"] < cfg.underexposed_global_mean
            and f["fg_brightness_mean"] < cfg.underexposed_fg_mean):
        d.append(Defect("underexposed", "lighting", "major",
                        f"Image is underexposed (mean {f['brightness_mean']:.0f}, product mean "
                        f"{f['fg_brightness_mean']:.0f}).", f["fg_brightness_mean"], cfg.underexposed_fg_mean))
    if f["fg_brightness_mean"] > cfg.max_fg_brightness or f["fg_bright_clip_fraction"] > cfg.max_bright_clip_fraction:
        d.append(Defect("overexposed", "lighting", "major",
                        f"Product is overexposed (mean {f['fg_brightness_mean']:.0f}, "
                        f"{100 * f['fg_bright_clip_fraction']:.0f}% clipped white).",
                        f["fg_brightness_mean"], cfg.max_fg_brightness))
    elif f["fg_dark_clip_fraction"] > cfg.max_dark_clip_fraction:
        d.append(Defect("underexposed", "lighting", "major",
                        f"{100 * f['fg_dark_clip_fraction']:.0f}% of product pixels are crushed to black.",
                        f["fg_dark_clip_fraction"], cfg.max_dark_clip_fraction))
    if (neutral_bg and f["fill_ratio"] >= cfg.min_fill_ratio
            and (f["dynamic_range"] < cfg.min_dynamic_range or f["contrast_std"] < cfg.min_contrast_std)):
        d.append(Defect("low_contrast", "lighting", "major",
                        f"Low contrast (std {f['contrast_std']:.1f}, dynamic range {f['dynamic_range']:.0f}).",
                        f["dynamic_range"], cfg.min_dynamic_range))
    if f["bg_white_ratio"] < cfg.min_bg_white_ratio:
        d.append(Defect("non_white_background", "background", "major",
                        f"Only {100 * f['bg_white_ratio']:.0f}% of the background is white/neutral "
                        f"(required {100 * cfg.min_bg_white_ratio:.0f}%).", f["bg_white_ratio"], cfg.min_bg_white_ratio))
    if f["bg_edge_density"] > cfg.max_bg_edge_density:
        d.append(Defect("cluttered_background", "background", "major",
                        f"Background edge density {f['bg_edge_density']:.3f} suggests clutter or extra objects.",
                        f["bg_edge_density"], cfg.max_bg_edge_density))
    if f["bg_std"] > cfg.max_bg_std:
        d.append(Defect("textured_background", "background", "major",
                        f"Background intensity varies strongly (std {f['bg_std']:.1f}).", f["bg_std"], cfg.max_bg_std))
    if f["fill_ratio"] > cfg.max_fill_ratio and f["n_components"] >= cfg.clutter_min_components:
        d.append(Defect("cluttered_background", "background", "major",
                        f"{int(f['n_components'])} separate regions spread over the whole frame "
                        "(extra objects in the background).", f["n_components"], cfg.clutter_min_components))
    if f["seg_success"] < 0.5:
        d.append(Defect("segmentation_failed", "positioning", "minor",
                        "Product could not be reliably separated from the background; positioning checks are unreliable."))
    else:
        if f["fill_ratio"] < cfg.min_fill_ratio:
            d.append(Defect("product_too_small", "positioning", "major",
                            f"Product occupies only {100 * f['fill_ratio']:.1f}% of the frame.", f["fill_ratio"], cfg.min_fill_ratio))
        if f["fill_ratio"] > cfg.max_fill_ratio:
            d.append(Defect("product_too_large", "positioning", "major",
                            f"Product box covers {100 * f['fill_ratio']:.0f}% of the frame.", f["fill_ratio"], cfg.max_fill_ratio))
        if f["center_offset"] > cfg.max_center_offset:
            d.append(Defect("off_centre", "positioning", "major",
                            f"Product centre is offset by {100 * f['center_offset']:.0f}% of the frame.",
                            f["center_offset"], cfg.max_center_offset))
        if f["sides_touching"] >= 1:
            d.append(Defect("cropped", "positioning", "major",
                            f"Product touches {int(f['sides_touching'])} image border(s); it may be cut off.",
                            f["sides_touching"], 0))
        if f["secondary_area_ratio"] > cfg.max_secondary_area_ratio:
            d.append(Defect("multiple_regions", "positioning", "minor",
                            f"{int(f['n_components'])} separate foreground regions detected.",
                            f["secondary_area_ratio"], cfg.max_secondary_area_ratio))
    return d


def rule_label(defects: list[Defect]) -> str:
    """Single label = highest-priority category with a major/critical defect."""
    blocking = {x.category for x in defects if x.severity in ("major", "critical")}
    for cat in RULE_PRIORITY:
        if cat in blocking:
            return CATEGORY_TO_LABEL[cat]
    return GOOD


def build_quality_report(features: dict[str, float], cfg: InspectionConfig = DEFAULT_CONFIG,
                         integrity_problems: list[dict] | None = None) -> QualityReport:
    defects = detect_defects(features, cfg)
    for p in integrity_problems or []:
        defects.insert(0, Defect(p["code"], "resolution" if p["code"] != "aspect_ratio" else "positioning",
                                 p["severity"], p["message"]))
    scores = metric_scores(features, cfg)
    score = overall_score(scores, cfg)
    blocking = [x for x in defects if x.severity in ("major", "critical")]
    status = "PASS" if not blocking and score >= cfg.pass_score else "FAIL"
    reasons = [x.message for x in blocking]
    if not blocking and score < cfg.pass_score:
        reasons.append(f"Overall score {score:.1f} is below the pass mark {cfg.pass_score:.0f}.")
    recs = []
    for x in defects:
        if x.recommendation and x.recommendation not in recs:
            recs.append(x.recommendation)
    return QualityReport(score, scores, defects, status, rule_label(defects), reasons, recs)
