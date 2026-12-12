"""Generate the architecture diagram, DIP intermediate-stage figures and a sample report.

Run from the project root:  python scripts/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from config import (DEFAULT_CONFIG, DOCS_DIR, REPORTS_DIR, RF_MODEL_PATH, SAMPLES_DIR,  # noqa: E402
                    VISUALIZATIONS_DIR, ensure_directories)
from modules.classification import MLQualityClassifier, ModelNotAvailableError  # noqa: E402
from modules.image_enhancement import enhance_image  # noqa: E402
from modules.image_loader import load_image_path  # noqa: E402
from modules.inspector import run_inspection  # noqa: E402
from modules.preprocessing import apply_clahe, to_gray  # noqa: E402
from modules.report_generator import build_report_dict, render_html_report, save_report  # noqa: E402
from modules.segmentation import draw_segmentation_overlay  # noqa: E402

DIP_COLOR, ML_COLOR, IO_COLOR, OUT_COLOR = "#dbe9ff", "#ffe4c7", "#e8e8e8", "#d9f2dd"


def architecture_diagram(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    fc=color, ec="#444", lw=1.1))
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=10.5, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=8.3, linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#333"))

    box(0.2, 5.3, 2.2, 1.6, "1. Acquisition", "Upload JPG/PNG/WEBP\nformat + corruption check\nRGB conversion\nintegrity checks", IO_COLOR)
    box(2.8, 5.3, 2.5, 1.6, "2. Preprocessing", "resize (INTER_AREA)\ngrey, HSV, normalise\nhist. equalisation, CLAHE\nGaussian / median / sharpen", DIP_COLOR)
    box(5.7, 5.3, 3.3, 1.6, "3. Quality metrics", "Laplacian variance (tiles, normalised)\nTenengrad, Canny edge density\nbrightness, clipping, std, p1-p99\nImmerkaer + Haar-MAD noise, impulses", DIP_COLOR)
    box(9.4, 5.3, 3.4, 1.6, "4. Segmentation", "border colour model (CIELAB dist.)\nOtsu threshold, erosion/dilation\nopening/closing, hole filling\nconnected components, contours", DIP_COLOR)
    box(9.4, 3.1, 3.4, 1.7, "5. Background & positioning", "HSV whiteness, saturation\nbackground std, Canny clutter\nbbox fill, centre offset\nborder contact, regions", DIP_COLOR)
    box(5.7, 3.1, 3.3, 1.7, "6. Feature vector", "36 interpretable DIP features\n(same input for every approach)", DIP_COLOR)
    box(2.8, 3.55, 2.5, 1.25, "7a. Baseline", "rule-based thresholds\n+ priority order", ML_COLOR)
    box(2.8, 2.05, 2.5, 1.25, "7b. Improved", "Random Forest\n(Decision Tree alt.)", ML_COLOR)
    box(0.2, 2.05, 2.2, 2.75, "8. Decision", "0-100 weighted score\nPASS / FAIL\ndefects + reasons\nrecommendations\nlabel + confidence", OUT_COLOR)
    box(0.2, 0.2, 3.6, 1.45, "9. Outputs", "Streamlit UI (10 sections)\nHTML / JSON inspection report", OUT_COLOR)
    box(4.4, 0.2, 3.9, 1.45, "Optional enhancement", "gamma exposure, NL-means / median denoise\nCLAHE contrast, unsharp mask\nPSNR / SSIM", DIP_COLOR)
    box(8.9, 0.2, 3.9, 1.45, "Evaluation", "group split (no leakage), accuracy, P/R/F1\nconfusion matrices, IoU/Dice,\nPSNR/SSIM, timing, failure cases", ML_COLOR)

    arrow(2.4, 6.1, 2.8, 6.1)
    arrow(5.3, 6.1, 5.7, 6.1)
    arrow(9.0, 6.1, 9.4, 6.1)
    arrow(11.1, 5.3, 11.1, 4.8)
    arrow(9.4, 3.95, 9.0, 3.95)
    arrow(5.7, 4.15, 5.3, 4.15)
    arrow(5.7, 3.3, 5.3, 2.7)
    arrow(2.8, 4.15, 2.4, 3.9)
    arrow(2.8, 2.7, 2.4, 2.9)
    arrow(1.3, 2.05, 1.3, 1.65)
    ax.text(0.2, 7.05, "E-Commerce Image Quality Inspector: processing pipeline", fontsize=13, fontweight="bold")
    for i, (c, t) in enumerate([(DIP_COLOR, "DIP operation"), (ML_COLOR, "ML / evaluation"), (OUT_COLOR, "output"),
                                (IO_COLOR, "input")]):
        ax.add_patch(FancyBboxPatch((8.3 + i * 1.18, 6.98), 0.22, 0.16, boxstyle="round,pad=0.01", fc=c, ec="#444"))
        ax.text(8.58 + i * 1.18, 7.06, t, fontsize=8, va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def dip_stage_figure(path_in: Path, path_out: Path, model=None) -> None:
    loaded = load_image_path(path_in)
    out = run_inspection(loaded, DEFAULT_CONFIG, "border", model)
    a, seg = out.analysis, out.analysis.segmentation
    gray = to_gray(a.analysis_rgb)
    lap = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F, ksize=3), alpha=2)
    enh = enhance_image(a.analysis_rgb, a.features, seg.mask if seg.success else None).final
    panels = [("Original", a.analysis_rgb), ("Grayscale", gray), ("CLAHE", apply_clahe(a.analysis_rgb)),
              ("|Laplacian| x2", lap), ("Canny edges", cv2.Canny(gray, 50, 150)),
              ("Colour distance", seg.stages.get("Colour distance", seg.stages.get("Grey (blurred)"))),
              ("Otsu threshold", seg.stages["Threshold"]), ("Opened + closed", seg.stages["Closed"]),
              ("Final mask", seg.mask), ("Contour + bbox", draw_segmentation_overlay(a.analysis_rgb, seg)),
              ("Enhanced", enh)]
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(title, fontsize=10)
    q = out.quality
    axes.ravel()[-1].text(0, 0.95, f"{loaded.filename}\n\nScore {q.overall_score:.1f}  {q.status}\nRule: {q.rule_label}"
                          f"\nRF: {(out.ml or {}).get('label', 'n/a')}\n\n" + "\n".join(d.code for d in q.defects[:6]),
                          va="top", fontsize=9, family="monospace", transform=axes.ravel()[-1].transAxes)
    fig.tight_layout()
    fig.savefig(path_out, dpi=110)
    plt.close(fig)


def main() -> None:
    ensure_directories()
    architecture_diagram(DOCS_DIR / "architecture.png")
    print("docs/architecture.png")
    samples = sorted(SAMPLES_DIR.glob("*.jpg"))
    if not samples:
        raise SystemExit("No sample images. Run python scripts/prepare_dataset.py first.")
    chosen = {}
    for prefix in ("good_quality", "background_issue", "poor_positioning", "excessive_noise", "real_photo"):
        match = [p for p in samples if p.name.startswith(prefix)]
        if match:
            chosen[prefix] = match[0]
    try:
        model = MLQualityClassifier.load(RF_MODEL_PATH)
    except ModelNotAvailableError as exc:
        print(f"WARNING: {exc}")
        model = None
    for name, p in chosen.items():
        out_path = VISUALIZATIONS_DIR / f"dip_stages_{name}.png"
        dip_stage_figure(p, out_path, model)
        print(out_path.relative_to(PROJECT_ROOT))
    src = chosen.get("background_issue", samples[0])
    loaded = load_image_path(src)
    out = run_inspection(loaded, DEFAULT_CONFIG, "border", model)
    enh = enhance_image(out.analysis.analysis_rgb, out.analysis.features)
    rep = build_report_dict(loaded.filename, {"format": loaded.file_format, **out.file_info}, out.analysis,
                            out.quality, DEFAULT_CONFIG, out.ml, enh.steps_applied)
    html_text = render_html_report(rep, {"Original": loaded.rgb,
                                         "Segmentation": draw_segmentation_overlay(out.analysis.analysis_rgb,
                                                                                   out.analysis.segmentation),
                                         "Mask": out.analysis.segmentation.mask, "Enhanced": enh.final})
    j, h = save_report(rep, html_text, REPORTS_DIR, "sample_inspection")
    print(h.relative_to(PROJECT_ROOT), j.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
