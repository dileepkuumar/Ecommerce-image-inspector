"""Central configuration for the E-Commerce Image Quality Inspector.

All thresholds are *demonstration defaults* for this course project. They are
not taken from any real marketplace policy (Amazon, Flipkart, etc.). They were
chosen from DIP reasoning and checked against the TRAINING split of the
synthetic dataset only (never the test split). Change them here or from the
Streamlit sidebar.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (pathlib, relative to this file so the project runs from any cwd)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
SYNTHETIC_DIR = DATASET_DIR / "synthetic"
SAMPLES_DIR = DATASET_DIR / "samples"
LABELS_CSV = DATASET_DIR / "labels.csv"
REAL_LABELS_CSV = DATASET_DIR / "labels_real_world.csv"
FEATURES_CSV = PROCESSED_DIR / "features.csv"
REAL_FEATURES_CSV = PROCESSED_DIR / "features_real_world.csv"

MODELS_DIR = PROJECT_ROOT / "models"
RF_MODEL_PATH = MODELS_DIR / "quality_random_forest.joblib"
DT_MODEL_PATH = MODELS_DIR / "quality_decision_tree.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PROCESSED_IMAGES_DIR = OUTPUTS_DIR / "processed_images"
REPORTS_DIR = OUTPUTS_DIR / "reports"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"
EVAL_SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.json"

DOCS_DIR = PROJECT_ROOT / "docs"


def ensure_directories() -> None:
    """Create every output/data directory the project writes to."""
    for directory in (
        RAW_DIR, PROCESSED_DIR, SYNTHETIC_DIR, SAMPLES_DIR, MODELS_DIR,
        PROCESSED_IMAGES_DIR, REPORTS_DIR, VISUALIZATIONS_DIR, DOCS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Class labels (single dominant defect per image)
# --------------------------------------------------------------------------
GOOD = "Good Quality"
LABELS = [
    GOOD,
    "Poor Sharpness",
    "Low Resolution",
    "Poor Lighting",
    "Excessive Noise",
    "Background Issue",
    "Poor Positioning",
]

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


# --------------------------------------------------------------------------
# Inspection thresholds and score weights
# --------------------------------------------------------------------------
def _default_weights() -> dict[str, float]:
    return {
        "sharpness": 0.20,
        "brightness": 0.12,
        "contrast": 0.08,
        "noise": 0.15,
        "resolution": 0.15,
        "background": 0.15,
        "positioning": 0.15,
    }


@dataclass
class InspectionConfig:
    # ---- acquisition / integrity ----
    min_width: int = 500                 # px, demo requirement
    min_height: int = 500                # px, demo requirement
    good_side: int = 1000                # px at which resolution sub-score reaches 100
    hard_min_side: int = 32              # below this the file is treated as invalid
    max_aspect_ratio: float = 3.0        # width/height or height/width
    analysis_max_side: int = 640         # images are downscaled (never upscaled) to this

    # ---- sharpness ----
    # Primary measure: contrast-normalised tile Laplacian variance
    # (sharpness_tile / (grey_std^2 + 1)); 50 points at the threshold.
    min_sharpness_norm: float = 0.25
    good_sharpness_norm: float = 1.2

    # ---- brightness / exposure (grey levels 0-255) ----
    underexposed_global_mean: float = 150.0   # whole-image mean below this ...
    underexposed_fg_mean: float = 45.0        # ... AND product mean below this = underexposed
    max_fg_brightness: float = 220.0          # product mean above this = overexposed
    max_bright_clip_fraction: float = 0.30    # product pixels >= 250
    max_dark_clip_fraction: float = 0.40      # product pixels <= 10

    # ---- contrast ----
    min_contrast_std: float = 18.0       # global grey standard deviation
    min_dynamic_range: float = 80.0      # p99 - p1 grey levels

    # ---- noise ----
    max_noise_sigma: float = 2.5         # edge-excluded Immerkaer estimate (grey levels)
    bad_noise_sigma: float = 12.0
    max_impulse_ratio: float = 0.002     # salt-and-pepper pixel fraction

    # ---- background ----
    bg_white_value_min: int = 215        # HSV V for a "white" pixel
    bg_white_sat_max: int = 35           # HSV S for a "white" pixel
    min_bg_white_ratio: float = 0.80     # share of background pixels that are white/neutral
    max_bg_edge_density: float = 0.02    # Canny edge share in background (clutter)
    max_bg_std: float = 32.0             # grey std inside background (texture/gradient)
    neutral_bg_max_saturation: float = 40.0  # bg saturation below this = neutral (lighting checks apply)
    clutter_min_components: int = 3      # >= this many regions AND huge foreground box = clutter

    # ---- positioning ----
    min_fill_ratio: float = 0.06         # bbox area / image area
    max_fill_ratio: float = 0.85
    max_center_offset: float = 0.15      # normalised distance of bbox centre from image centre
    min_margin_ratio: float = 0.012      # bbox closer than this to a border = cropped/touching
    max_secondary_area_ratio: float = 1.0  # other regions vs main region (minor defect only)

    # ---- segmentation ----
    seg_min_delta_e: float = 12.0        # minimum colour distance from the background
    seg_min_component_ratio: float = 0.004

    # ---- overall score ----
    pass_score: float = 70.0
    weights: dict[str, float] = field(default_factory=_default_weights)

    def to_dict(self) -> dict:
        return asdict(self)

    def updated(self, **changes) -> "InspectionConfig":
        return replace(self, **changes)


DEFAULT_CONFIG = InspectionConfig()

RANDOM_SEED = 42
