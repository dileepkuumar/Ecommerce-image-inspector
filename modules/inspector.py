"""End-to-end inspection of one image (used by the Streamlit app and the CLI)."""
from __future__ import annotations

from dataclasses import dataclass

from config import DEFAULT_CONFIG, InspectionConfig
from modules.classification import MLQualityClassifier
from modules.feature_extraction import AnalysisResult, analyze_image
from modules.image_loader import LoadedImage, check_integrity
from modules.scoring import QualityReport, build_quality_report


@dataclass
class InspectionOutcome:
    analysis: AnalysisResult
    quality: QualityReport
    integrity: list[dict]
    ml: dict | None = None

    @property
    def file_info(self) -> dict:
        h, w = self.analysis.original_hw
        return {"width": w, "height": h}


def run_inspection(loaded: LoadedImage, cfg: InspectionConfig = DEFAULT_CONFIG, seg_method: str = "border",
                   model: MLQualityClassifier | None = None) -> InspectionOutcome:
    integrity = check_integrity(loaded.rgb, cfg)
    analysis = analyze_image(loaded.rgb, cfg, seg_method)
    quality = build_quality_report(analysis.features, cfg, integrity)
    ml = None
    if model is not None:
        label, proba = model.predict_one(analysis.features)
        ml = {"model": model.name, "label": label, "probabilities": proba}
    return InspectionOutcome(analysis, quality, integrity, ml)
