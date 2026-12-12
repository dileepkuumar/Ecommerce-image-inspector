"""Command-line inspection of one or more images.

Examples (from the project root):
    python models/predict.py dataset/samples/*.jpg
    python models/predict.py my_photo.webp --model dt --save-report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG, DT_MODEL_PATH, REPORTS_DIR, RF_MODEL_PATH  # noqa: E402
from modules.classification import MLQualityClassifier, ModelNotAvailableError  # noqa: E402
from modules.image_loader import ImageLoadError, load_image_path  # noqa: E402
from modules.inspector import run_inspection  # noqa: E402
from modules.report_generator import build_report_dict, render_html_report, save_report  # noqa: E402
from modules.segmentation import draw_segmentation_overlay  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--model", choices=["rf", "dt", "none"], default="rf")
    ap.add_argument("--segmentation", choices=["border", "otsu", "grabcut"], default="border")
    ap.add_argument("--save-report", action="store_true", help="write HTML+JSON reports to outputs/reports")
    args = ap.parse_args()

    model = None
    if args.model != "none":
        try:
            model = MLQualityClassifier.load(RF_MODEL_PATH if args.model == "rf" else DT_MODEL_PATH)
        except ModelNotAvailableError as exc:
            print(f"WARNING: {exc}\nContinuing with the rule-based baseline only.", file=sys.stderr)

    exit_code = 0
    for path in args.images:
        try:
            loaded = load_image_path(path)
        except ImageLoadError as exc:
            print(json.dumps({"file": str(path), "error": str(exc)}))
            exit_code = 1
            continue
        out = run_inspection(loaded, DEFAULT_CONFIG, args.segmentation, model)
        q = out.quality
        print(json.dumps({"file": path.name, "status": q.status, "score": round(q.overall_score, 1),
                          "rule_label": q.rule_label, "ml_label": (out.ml or {}).get("label"),
                          "defects": [d.code for d in q.defects]}))
        if args.save_report:
            rep = build_report_dict(path.name, {"format": loaded.file_format, **out.file_info}, out.analysis, q,
                                    DEFAULT_CONFIG, out.ml)
            html_text = render_html_report(rep, {
                "Original": loaded.rgb,
                "Segmentation": draw_segmentation_overlay(out.analysis.analysis_rgb, out.analysis.segmentation)})
            j, h = save_report(rep, html_text, REPORTS_DIR, path.stem)
            print(f"  report: {h.relative_to(PROJECT_ROOT)}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
