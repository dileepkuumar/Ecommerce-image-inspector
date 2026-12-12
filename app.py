"""E-Commerce Image Quality Inspector: Streamlit user interface.

Run from the project root:   streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

from config import (DEFAULT_CONFIG, DOCS_DIR, DT_MODEL_PATH, EVAL_SUMMARY_PATH, LABELS,  # noqa: E402
                    REPORTS_DIR, RF_MODEL_PATH, SAMPLES_DIR, SUPPORTED_EXTENSIONS, VISUALIZATIONS_DIR,
                    InspectionConfig, ensure_directories)
from modules.classification import MLQualityClassifier, ModelNotAvailableError  # noqa: E402
from modules.image_enhancement import compare_images, enhance_image  # noqa: E402
from modules.image_loader import ImageLoadError, LoadedImage, load_image_bytes  # noqa: E402
from modules.inspector import run_inspection  # noqa: E402
from modules.preprocessing import hsv_channels_for_display, preprocess_pipeline  # noqa: E402
from modules.report_generator import (DISCLAIMER, build_report_dict, render_html_report,  # noqa: E402
                                      save_report)
from modules.scoring import build_quality_report  # noqa: E402
from modules.feature_extraction import analyze_image  # noqa: E402
from modules.segmentation import SEGMENTATION_METHODS, draw_segmentation_overlay  # noqa: E402

st.set_page_config(page_title="E-Commerce Image Quality Inspector", page_icon="🔍", layout="wide")
ensure_directories()

PAGES = [
    "1. Home / Project Overview",
    "2. Upload Image",
    "3. Image Quality Analysis",
    "4. DIP Processing Visualization",
    "5. Segmentation & Background Analysis",
    "6. AI Quality Classification",
    "7. Image Enhancement",
    "8. Baseline vs Improved Comparison",
    "9. Evaluation Dashboard",
    "10. Download Inspection Report",
]
SEG_LABELS = {"border": "Border colour model + Otsu (default)", "otsu": "Grey-level Otsu (baseline)",
              "grabcut": "GrabCut refinement (slower)"}

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
div[data-testid="stMetric"] {background: #f6f8fa; border: 1px solid #e1e4e8; border-radius: 10px; padding: 10px 14px;}
.badge-pass {background:#1a7f37;color:white;padding:6px 16px;border-radius:8px;font-weight:700;font-size:1.1rem;}
.badge-fail {background:#cf222e;color:white;padding:6px 16px;border-radius:8px;font-weight:700;font-size:1.1rem;}
.small-note {color:#57606a;font-size:0.85rem;}
</style>
""", unsafe_allow_html=True)


# =====================================================================
# Cached resources
# =====================================================================
@st.cache_resource(show_spinner=False)
def load_model(path_str: str, mtime: float):
    return MLQualityClassifier.load(Path(path_str))


def get_model(path: Path) -> tuple[MLQualityClassifier | None, str | None]:
    if not path.exists():
        return None, f"Model file `{path.name}` not found. Train it with `python models/train_model.py`."
    try:
        return load_model(str(path), path.stat().st_mtime), None
    except ModelNotAvailableError as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def load_eval_summary(mtime: float) -> dict:
    return json.loads(EVAL_SUMMARY_PATH.read_text())


def eval_summary() -> dict | None:
    return load_eval_summary(EVAL_SUMMARY_PATH.stat().st_mtime) if EVAL_SUMMARY_PATH.exists() else None


# =====================================================================
# Sidebar: navigation + configurable thresholds
# =====================================================================
def sidebar() -> tuple[str, InspectionConfig, str]:
    st.sidebar.title("🔍 Image Inspector")
    page = st.sidebar.radio("Section", PAGES, key="page", label_visibility="collapsed")
    st.sidebar.divider()
    seg_method = st.sidebar.selectbox("Segmentation method", SEGMENTATION_METHODS,
                                      format_func=lambda m: SEG_LABELS[m], key="seg_method")
    d = DEFAULT_CONFIG
    with st.sidebar.expander("Inspection thresholds (demo rules)"):
        st.caption("Demonstration defaults, not real marketplace policy.")
        min_res = st.number_input("Minimum width & height (px)", 50, 4000, d.min_width, 50)
        sharp = st.slider("Min normalised sharpness", 0.02, 2.0, float(d.min_sharpness_norm), 0.01)
        noise = st.slider("Max noise sigma", 0.5, 15.0, float(d.max_noise_sigma), 0.1)
        white = st.slider("Min white background share", 0.3, 1.0, float(d.min_bg_white_ratio), 0.01)
        fill_lo, fill_hi = st.slider("Allowed product box area", 0.0, 1.0,
                                     (float(d.min_fill_ratio), float(d.max_fill_ratio)), 0.01)
        offset = st.slider("Max centre offset", 0.02, 0.5, float(d.max_center_offset), 0.01)
        pass_score = st.slider("Pass mark (score)", 30, 95, int(d.pass_score), 1)
    with st.sidebar.expander("Score weights"):
        weights = {k: st.slider(k.capitalize(), 0.0, 1.0, float(v), 0.01, key=f"w_{k}") for k, v in d.weights.items()}
        if sum(weights.values()) <= 0:
            st.error("At least one weight must be above zero; using defaults.")
            weights = dict(d.weights)
    cfg = d.updated(min_width=int(min_res), min_height=int(min_res), min_sharpness_norm=sharp,
                    max_noise_sigma=noise, min_bg_white_ratio=white, min_fill_ratio=fill_lo,
                    max_fill_ratio=fill_hi, max_center_offset=offset, pass_score=float(pass_score),
                    weights=weights)
    st.sidebar.divider()
    loaded: LoadedImage | None = st.session_state.get("loaded")
    if loaded is not None:
        st.sidebar.image(loaded.rgb, caption=loaded.filename, width="stretch")
    else:
        st.sidebar.info("No image loaded yet. Go to **2. Upload Image**.")
    return page, cfg, seg_method


# =====================================================================
# Helpers
# =====================================================================
def show_grid(images: dict[str, np.ndarray], ncols: int = 4) -> None:
    items = list(images.items())
    for i in range(0, len(items), ncols):
        cols = st.columns(ncols)
        for col, (name, img) in zip(cols, items[i:i + ncols]):
            col.image(img, caption=name, width="stretch", clamp=True)


def require_image() -> LoadedImage | None:
    loaded = st.session_state.get("loaded")
    if loaded is None:
        st.warning("Load an image first in **2. Upload Image** (or choose one of the samples there).")
    return loaded


def get_outcome(cfg: InspectionConfig, seg_method: str):
    """Run (or reuse) the full inspection for the current image + settings."""
    loaded = st.session_state.get("loaded")
    if loaded is None:
        return None
    key = (st.session_state["image_hash"], seg_method, json.dumps(cfg.to_dict(), sort_keys=True))
    if st.session_state.get("outcome_key") != key:
        model, _ = get_model(RF_MODEL_PATH)
        with st.spinner("Running DIP pipeline ..."):
            st.session_state["outcome"] = run_inspection(loaded, cfg, seg_method, model)
        st.session_state["outcome_key"] = key
    return st.session_state["outcome"]


def set_image(data: bytes, name: str) -> None:
    try:
        loaded = load_image_bytes(data, name)
    except ImageLoadError as exc:
        st.session_state.pop("loaded", None)
        st.error(f"Could not load the image: {exc}")
        return
    st.session_state["loaded"] = loaded
    st.session_state["image_hash"] = hashlib.sha1(data).hexdigest()
    st.session_state.pop("outcome_key", None)
    st.session_state.pop("enhancement", None)


def status_badge(status: str) -> str:
    return f"<span class='badge-{status.lower()}'>{status}</span>"


def histogram_figure(gray_before: np.ndarray, gray_after: np.ndarray, title_after: str):
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.hist(gray_before.ravel(), bins=64, range=(0, 255), alpha=0.6, label="Original grey", color="#57606a")
    ax.hist(gray_after.ravel(), bins=64, range=(0, 255), alpha=0.6, label=title_after, color="#0969da")
    ax.set_yscale("log")
    ax.set_xlabel("Grey level")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# =====================================================================
# Pages
# =====================================================================
def page_home() -> None:
    st.title("E-Commerce Image Quality Inspector")
    st.caption("Project 056: Automated E-commerce Image Quality and Compliance Inspector, "
               "a Digital Image Processing course project")
    st.markdown("""
This application analyses a product photo and decides whether it meets **configurable, marketplace-style**
image requirements. It measures sharpness, exposure, contrast, noise and resolution, segments the product from
the background, checks the background and the product's position, then classifies the image with a
**rule-based baseline** and an **improved machine-learning classifier** (Random Forest on the same DIP features).
""")
    c1, c2, c3, c4 = st.columns(4)
    s = eval_summary()
    if s:
        a = s["approaches"]
        c1.metric("Baseline macro-F1 (test)", f"{a['Rule-based baseline']['f1_macro']:.3f}")
        c2.metric("Random Forest macro-F1 (test)", f"{a['Random Forest']['f1_macro']:.3f}")
        c3.metric("Border-model segmentation IoU", f"{s['segmentation']['overall']['border']['iou']:.3f}")
        if "real_world" in s:
            c4.metric("Real photos flagged non-compliant", f"{s['real_world']['fail_rate']:.0%}")
        st.caption("Scores above are on SYNTHETIC test data (see Evaluation Dashboard); not real-world accuracy.")
    else:
        st.info("Run `python scripts/run_evaluation.py` to populate the evaluation results.")
    arch = DOCS_DIR / "architecture.png"
    if arch.exists():
        st.subheader("Processing pipeline")
        st.image(str(arch), width="stretch")
    st.subheader("What is checked")
    st.dataframe(pd.DataFrame([
        ["Sharpness", "Tile-based Laplacian variance, normalised by contrast; Tenengrad", "Poor Sharpness"],
        ["Resolution / integrity", "Width, height, aspect ratio, blank image", "Low Resolution"],
        ["Brightness / contrast", "Product-region mean, clipping, grey std, p1-p99 range", "Poor Lighting"],
        ["Noise", "Edge-excluded Immerkaer sigma, Haar-wavelet MAD, impulse ratio", "Excessive Noise"],
        ["Background", "Border colour model, CIELAB distance, Otsu, morphology; HSV whiteness, Canny clutter", "Background Issue"],
        ["Positioning", "Connected components, bounding box, centroid offset, border contact", "Poor Positioning"],
    ], columns=["Aspect", "DIP technique", "Defect label"]), hide_index=True, width="stretch")
    st.warning(DISCLAIMER)


def page_upload() -> None:
    st.header("2. Upload Image")
    up = st.file_uploader("Product image (JPG, JPEG, PNG, WEBP)", type=[e.strip(".") for e in SUPPORTED_EXTENSIONS])
    if up is not None:
        data = up.getvalue()
        if st.session_state.get("upload_name") != (up.name, len(data)):
            st.session_state["upload_name"] = (up.name, len(data))
            set_image(data, up.name)
    samples = sorted(p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS) \
        if SAMPLES_DIR.exists() else []
    if samples:
        st.markdown("**…or try a sample image** (synthetic test-split images + real photos):")
        choice = st.selectbox("Sample", ["(none)"] + [p.name for p in samples], key="sample_choice")
        if choice != "(none)" and st.button("Load sample", type="primary"):
            path = SAMPLES_DIR / choice
            st.session_state["upload_name"] = None
            set_image(path.read_bytes(), path.name)
    loaded = st.session_state.get("loaded")
    if loaded is None:
        return
    c1, c2 = st.columns([3, 2])
    c1.image(loaded.rgb, caption=loaded.filename, width="stretch")
    with c2:
        st.subheader("File details")
        st.dataframe(pd.DataFrame({"Property": ["File", "Format", "Original mode", "Width", "Height", "Size"],
                                   "Value": [loaded.filename, loaded.file_format, loaded.original_mode,
                                             f"{loaded.width} px", f"{loaded.height} px",
                                             f"{loaded.file_size_bytes / 1024:.1f} KB"]}),
                     hide_index=True, width="stretch")
        for w in loaded.warnings:
            st.info(w)
        from modules.image_loader import check_integrity
        problems = check_integrity(loaded.rgb, DEFAULT_CONFIG)
        if problems:
            for p in problems:
                st.error(f"Integrity ({p['severity']}): {p['message']}")
        else:
            st.success("Format and integrity checks passed. Continue to **3. Image Quality Analysis**.")


def page_quality(cfg, seg_method) -> None:
    st.header("3. Image Quality Analysis")
    if require_image() is None:
        return
    out = get_outcome(cfg, seg_method)
    q, f = out.quality, out.analysis.features
    c1, c2, c3 = st.columns([1.1, 1, 1])
    c1.metric("Overall quality score", f"{q.overall_score:.1f} / 100")
    c2.markdown(f"<br>{status_badge(q.status)}&nbsp; pass mark {cfg.pass_score:.0f}", unsafe_allow_html=True)
    c3.metric("Rule-based label", q.rule_label)
    st.caption("Configurable project-specific score (50 = exactly at a threshold). Not a validated marketplace score.")

    cols = st.columns(len(q.metric_scores))
    for col, (k, v) in zip(cols, q.metric_scores.items()):
        col.metric(k.capitalize(), f"{v:.0f}")
    st.bar_chart(pd.DataFrame({"score": q.metric_scores}), height=230)

    left, right = st.columns(2)
    with left:
        st.subheader("Detected defects")
        if q.defects:
            st.dataframe(pd.DataFrame([{"Severity": d.severity, "Category": d.category, "Finding": d.message}
                                       for d in q.defects]), hide_index=True, width="stretch")
        else:
            st.success("No defects detected.")
        if q.reasons:
            st.subheader("Reasons for rejection")
            for r in q.reasons:
                st.markdown(f"- {r}")
    with right:
        st.subheader("Improvement suggestions")
        for r in q.recommendations or ["None needed."]:
            st.markdown(f"- {r}")
        st.subheader("Key measurements")
        show = ["width", "height", "sharpness_normalized", "sharpness_tile", "noise_sigma", "impulse_noise_ratio",
                "brightness_mean", "fg_brightness_mean", "contrast_std", "dynamic_range"]
        st.dataframe(pd.DataFrame({"Measurement": show, "Value": [round(f[k], 4) for k in show]}),
                     hide_index=True, width="stretch")
    with st.expander("All measured features"):
        st.dataframe(pd.DataFrame({"feature": list(f), "value": [round(v, 5) for v in f.values()]}),
                     hide_index=True, width="stretch")
    st.caption(f"Processing time: {out.analysis.timings_ms['total']:.0f} ms "
               f"(analysis copy {out.analysis.analysis_rgb.shape[1]}x{out.analysis.analysis_rgb.shape[0]} px).")


def page_dip(cfg, seg_method) -> None:
    st.header("4. DIP Processing Visualization")
    loaded = require_image()
    if loaded is None:
        return
    stages = preprocess_pipeline(loaded.rgb, cfg.analysis_max_side)
    st.markdown("Every operation is implemented with OpenCV/NumPy. The **analysis copy** is downscaled "
                "(INTER_AREA, never upscaled) so measurements are comparable across image sizes.")
    first = {"Original": loaded.rgb, "Preprocessed (resized)": stages["Resized"], "Grayscale": stages["Grayscale"],
             "Normalized (min-max)": stages["Normalized"]}
    show_grid(first, 4)
    st.subheader("HSV colour space")
    show_grid(hsv_channels_for_display(stages["HSV (as RGB view)"]), 3)
    st.subheader("Contrast enhancement")
    show_grid({"Histogram equalization (Y channel)": stages["Histogram equalized"], "CLAHE (L channel)": stages["CLAHE"]}, 2)
    c1, c2 = st.columns(2)
    gray = stages["Grayscale"]
    c1.pyplot(histogram_figure(gray, cv2.cvtColor(stages["Histogram equalized"], cv2.COLOR_RGB2GRAY), "Equalized"))
    c2.pyplot(histogram_figure(gray, cv2.cvtColor(stages["CLAHE"], cv2.COLOR_RGB2GRAY), "CLAHE"))
    st.subheader("Noise reduction and sharpening")
    show_grid({"Gaussian blur 5x5": stages["Gaussian blur"], "Median filter 5x5": stages["Median filter"],
               "Laplacian sharpening": stages["Sharpened"]}, 3)
    st.subheader("Measurement maps")
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F, ksize=3))
    lap_vis = np.clip(lap / max(np.percentile(lap, 99.5), 1e-6) * 255, 0, 255).astype(np.uint8)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sob = np.hypot(gx, gy)
    sob_vis = np.clip(sob / max(np.percentile(sob, 99.5), 1e-6) * 255, 0, 255).astype(np.uint8)
    residual = cv2.absdiff(gray, cv2.medianBlur(gray, 3))
    res_vis = np.clip(residual.astype(np.float32) * 8, 0, 255).astype(np.uint8)
    show_grid({"|Laplacian| (sharpness)": lap_vis, "Sobel magnitude (Tenengrad)": sob_vis,
               "Canny edges": cv2.Canny(gray, 50, 150), "Median residual x8 (noise)": res_vis}, 4)
    out = get_outcome(cfg, seg_method)
    f = out.analysis.features
    st.caption(f"Normalised sharpness {f['sharpness_normalized']:.3f} · tile Laplacian variance "
               f"{f['sharpness_tile']:.0f} · noise sigma {f['noise_sigma']:.2f} · impulse ratio "
               f"{f['impulse_noise_ratio']:.4f}")


def page_segmentation(cfg, seg_method) -> None:
    st.header("5. Segmentation & Background Analysis")
    if require_image() is None:
        return
    out = get_outcome(cfg, seg_method)
    seg, a = out.analysis.segmentation, out.analysis
    st.markdown(f"Method: **{SEG_LABELS[seg.method]}** (change it in the sidebar).")
    (st.success if seg.success else st.error)(seg.message)
    show_grid({"Analysis image": a.analysis_rgb, **seg.stages}, 4)
    st.subheader("Contours, bounding box and centre")
    c1, c2 = st.columns([3, 2])
    c1.image(draw_segmentation_overlay(a.analysis_rgb, seg), width="stretch",
             caption="Green: product mask · Red: contour · Orange: bounding box/centre · Blue cross: image centre")
    with c2:
        p, b = a.positioning, a.background
        st.metric("Product foreground", f"{100 * p['fg_ratio']:.1f}% of pixels")
        st.metric("Bounding box area", f"{100 * p['fill_ratio']:.1f}% of frame")
        st.metric("Centre offset", f"{100 * p['center_offset']:.1f}% of frame")
        st.metric("Separate regions", f"{int(p['n_components'])}")
        st.metric("White/neutral background", f"{100 * b['bg_white_ratio']:.1f}%")
    st.subheader("Background and positioning checks")
    rows = [
        ["Background predominantly white/neutral", f"{100 * b['bg_white_ratio']:.1f}% white", b["bg_white_ratio"] >= cfg.min_bg_white_ratio],
        ["Background free of clutter (Canny edges)", f"{b['bg_edge_density']:.4f}", b["bg_edge_density"] <= cfg.max_bg_edge_density],
        ["Background evenly lit / untextured", f"std {b['bg_std']:.1f}", b["bg_std"] <= cfg.max_bg_std],
        ["Product separated from background", seg.message, bool(seg.success)],
        ["Product not touching image borders", f"{int(p['sides_touching'])} side(s) touching", p["sides_touching"] == 0],
        ["Product approximately centred", f"offset {p['center_offset']:.3f}", p["center_offset"] <= cfg.max_center_offset],
        ["Product size suitable", f"box {p['fill_ratio']:.3f}", cfg.min_fill_ratio <= p["fill_ratio"] <= cfg.max_fill_ratio],
        ["Single main foreground region", f"{int(p['n_components'])} region(s)", p["secondary_area_ratio"] <= cfg.max_secondary_area_ratio],
    ]
    st.dataframe(pd.DataFrame([{"Check": r[0], "Measured": r[1], "Result": "✅ pass" if r[2] else "❌ fail"} for r in rows]),
                 hide_index=True, width="stretch")
    st.info("Classical segmentation assumes a fairly uniform background that dominates the image border. It may "
            "fail on complex/cluttered backgrounds, on white products on white backgrounds, and when the product "
            "fills the frame. GrabCut can refine edges but has the same assumptions.")


def page_classification(cfg, seg_method) -> None:
    st.header("6. AI Quality Classification")
    if require_image() is None:
        return
    out = get_outcome(cfg, seg_method)
    f = out.analysis.features
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Baseline: rules")
        st.metric("Prediction", out.quality.rule_label)
        reasons = [d.message for d in out.quality.defects if d.severity != "minor"]
        st.caption("Highest-priority failed rule (resolution > noise > sharpness > lighting > background > positioning).")
        for r in reasons[:6]:
            st.markdown(f"- {r}")
    rf, rf_err = get_model(RF_MODEL_PATH)
    dt, dt_err = get_model(DT_MODEL_PATH)
    with c2:
        st.subheader("Improved: Random Forest")
        if rf is None:
            st.warning(rf_err)
        else:
            label, proba = rf.predict_one(f)
            st.metric("Prediction", label, f"{proba[label]:.0%} confidence", delta_color="off")
            st.bar_chart(pd.DataFrame({"probability": proba}), height=260, horizontal=True)
    with c3:
        st.subheader("Alternative: Decision Tree")
        if dt is None:
            st.warning(dt_err)
        else:
            label, proba = dt.predict_one(f)
            st.metric("Prediction", label, f"{proba[label]:.0%} leaf purity", delta_color="off")
            st.caption(f"Tree depth {dt.estimator.get_depth()}, {dt.estimator.get_n_leaves()} leaves.")
    for m in (rf, dt):
        if m is not None and m.metadata.get("version_warning"):
            st.info(m.metadata["version_warning"])
            break
    if rf is not None:
        st.subheader("What the Random Forest relies on")
        imp = rf.feature_importances()
        st.bar_chart(imp.head(15).rename("importance"), height=320)
        st.caption(f"Trained on synthetic data ({rf.metadata.get('n_train_plus_val', '?')} images); "
                   f"validation macro-F1 {rf.metadata.get('val_f1_macro', float('nan')):.3f}. "
                   "Predictions on real photos may differ (domain shift).")


def page_enhancement(cfg, seg_method) -> None:
    st.header("7. Image Enhancement")
    loaded = require_image()
    if loaded is None:
        return
    out = get_outcome(cfg, seg_method)
    adaptive = st.toggle("Adaptive (apply only the steps the metrics call for)", value=True)
    key = (st.session_state["outcome_key"], adaptive)
    if st.session_state.get("enhancement_key") != key:
        with st.spinner("Enhancing ..."):
            mask = out.analysis.segmentation.mask if out.analysis.segmentation.success else None
            # Enhance at analysis size so the mask matches; very large images are slow with NL-means.
            st.session_state["enhancement"] = enhance_image(out.analysis.analysis_rgb, out.analysis.features, mask, adaptive)
            st.session_state["enhancement_key"] = key
    enh = st.session_state["enhancement"]
    show_grid(enh.stages, 3)
    st.markdown("**Steps in the final image:** " + " → ".join(enh.steps_applied))
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Change vs original (PSNR / SSIM)")
        rows = []
        for name, img in enh.stages.items():
            if name == "Original":
                continue
            m = compare_images(enh.stages["Original"], img)
            rows.append({"Stage": name, "PSNR (dB)": None if m is None else round(m["psnr_db"], 2),
                         "SSIM": None if m is None else round(m["ssim"], 4)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Without a clean reference, PSNR/SSIM only show HOW MUCH the image changed, not whether it "
                   "improved. The Evaluation Dashboard reports true restoration PSNR/SSIM on synthetic data.")
    with c2:
        st.subheader("Re-inspection of the enhanced image")
        before = out.quality.overall_score
        re = analyze_image(enh.final, cfg, seg_method)
        re_q = build_quality_report(re.features, cfg)
        st.metric("Score after enhancement", f"{re_q.overall_score:.1f}", f"{re_q.overall_score - before:+.1f}")
        st.markdown(f"Status after enhancement: {status_badge(re_q.status)}", unsafe_allow_html=True)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(enh.final, cv2.COLOR_RGB2BGR))
        if ok:
            st.download_button("Download enhanced image (PNG)", buf.tobytes(),
                               file_name=Path(loaded.filename).stem + "_enhanced.png", mime="image/png")
    st.info("Enhancement improves visual quality of mild defects, but cannot reliably reconstruct missing product "
            "detail (strong blur, very low resolution, clipped highlights). Do not use it to hide defects.")


def page_comparison(cfg, seg_method) -> None:
    st.header("8. Baseline vs Improved Comparison")
    s = eval_summary()
    loaded = st.session_state.get("loaded")
    if loaded is not None:
        out = get_outcome(cfg, seg_method)
        st.subheader("This image")
        rows = [{"Approach": "Rule-based baseline", "Prediction": out.quality.rule_label}]
        for name, path in (("Decision Tree", DT_MODEL_PATH), ("Random Forest", RF_MODEL_PATH)):
            m, err = get_model(path)
            rows.append({"Approach": name, "Prediction": m.predict_one(out.analysis.features)[0] if m else f"n/a ({err})"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if not s:
        st.warning("No evaluation results yet. Run `python scripts/run_evaluation.py`.")
        return
    st.subheader(f"Held-out test split ({s['test_images']} synthetic images, {s['test_base_products']} unseen products)")
    table = pd.DataFrame([{"Approach": k, "Accuracy": v["accuracy"], "Precision (macro)": v["precision_macro"],
                           "Recall (macro)": v["recall_macro"], "Macro F1": v["f1_macro"],
                           "Classifier ms/img": v["classifier_ms_per_image"], "Total ms/img": v["total_ms_per_image"]}
                          for k, v in s["approaches"].items()])
    st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns[1:5]} | {c: "{:.2f}" for c in table.columns[5:]}),
                 hide_index=True, width="stretch")
    st.caption(f"Feature extraction (shared by all approaches): {s['feature_extraction_ms_per_image']:.0f} ms per image. "
               "Same test images for every approach.")
    cols = st.columns(3)
    for col, name in zip(cols, s["approaches"]):
        p = VISUALIZATIONS_DIR / f"confusion_{name.lower().replace(' ', '_').replace('-', '_')}.png"
        if p.exists():
            col.image(str(p), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Where the Random Forest is right and the rules are wrong**")
        st.dataframe(pd.DataFrame(list(s["where_rf_beats_rule"].items()), columns=["True class", "Images"]),
                     hide_index=True, width="stretch")
    with c2:
        st.markdown("**Where the rules are right and the Random Forest is wrong**")
        rb = s["where_rule_beats_rf"]
        st.dataframe(pd.DataFrame(list(rb.items()) or [("none", 0)], columns=["True class", "Images"]),
                     hide_index=True, width="stretch")
    st.markdown("""
**Why the learnt model does better:** the rules check one feature at a time against a fixed threshold and break ties
with a fixed priority order. The Random Forest combines features. For example, it separates a grey backdrop
(product contrast intact) from an underexposed white backdrop (everything darkened), and it handles zoomed-in
images that are both badly positioned and interpolation-blurred.
**Where it fails:** mild overexposure that never clips, very light products on white, and anything unlike the
synthetic training data (see the real-photo check in the Evaluation Dashboard).
""")
    p = VISUALIZATIONS_DIR / "sample_comparisons.png"
    if p.exists():
        st.subheader("Sample image-level comparisons (test split)")
        st.image(str(p), width="stretch")


def page_dashboard() -> None:
    st.header("9. Evaluation Dashboard")
    s = eval_summary()
    if not s:
        st.warning("No evaluation results yet. Run `python models/train_model.py` then `python scripts/run_evaluation.py`.")
        return
    st.warning("All classification numbers below are on SYNTHETIC test data and are NOT real-world performance.")
    a = s["approaches"]
    cols = st.columns(len(a))
    for col, (name, v) in zip(cols, a.items()):
        col.metric(name, f"F1 {v['f1_macro']:.3f}", f"accuracy {v['accuracy']:.3f}", delta_color="off")
    p = VISUALIZATIONS_DIR / "metric_comparison.png"
    if p.exists():
        st.image(str(p), width="stretch")
    st.subheader("Per-class results")
    name = st.selectbox("Approach", list(a))
    pc = pd.DataFrame(a[name]["per_class"])
    slug = name.lower().replace(" ", "_").replace("-", "_")
    fpfn_path = REPORTS_DIR / f"fp_fn_{slug}.csv"
    if fpfn_path.exists():
        pc = pc.merge(pd.read_csv(fpfn_path), on="class")
    st.dataframe(pc.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}), hide_index=True, width="stretch")

    st.subheader("Segmentation benchmark (IoU vs ground-truth masks)")
    seg = s["segmentation"]
    c1, c2 = st.columns(2)
    c1.dataframe(pd.DataFrame(seg["overall"]).T.rename(columns={"iou": "IoU", "dice": "Dice", "time_ms": "ms/img"})
                 .style.format("{:.3f}"), width="stretch")
    c2.dataframe(pd.DataFrame(seg["iou_by_label"]).T.style.format("{:.3f}"), width="stretch")
    st.caption("The border colour model is far more robust than grey-level Otsu on non-white backgrounds; Otsu is "
               "marginally better on clean white backgrounds. GrabCut adds little here and costs ~5x the time.")

    st.subheader("Enhancement benchmark (vs clean reference)")
    enh = pd.DataFrame(s["enhancement"]).T
    st.dataframe(enh.style.format("{:.3f}"), width="stretch")
    st.caption("Denoising restores noisy images well; exposure correction helps partially; sharpening cannot "
               "restore strongly blurred images (PSNR does not improve), as expected.")

    if "real_world" in s:
        st.subheader("Real-world photo check (external, weakly labelled)")
        rw = s["real_world"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Real photos", rw["n"])
        c2.metric("Flagged FAIL", f"{rw['fail_rate']:.1%}")
        c3.metric("Background defect detected", f"{rw['background_defect_rate']:.1%}")
        st.markdown(f"Source: {rw['source']}. These garment photos are taken on floors, beds and walls, so the "
                    "expected outcome is *non-compliant*.")
        c1, c2 = st.columns(2)
        c1.markdown("**Rule label (all checks)**")
        c1.dataframe(pd.DataFrame(list(rw["rule_label_counts"].items()), columns=["Label", "Images"]), hide_index=True)
        c2.markdown("**Rule label with the resolution check disabled**")
        c2.dataframe(pd.DataFrame(list(rw["rule_label_ignoring_resolution_counts"].items()), columns=["Label", "Images"]),
                     hide_index=True)
        st.caption("All photos are 400 px wide, below the 500 px demo minimum, so 'Low Resolution' wins the "
                   "single-label priority. The multi-label defect list still flags the background in almost all of them.")

    st.subheader("Documented failure cases (real test outputs)")
    p = VISUALIZATIONS_DIR / "failure_cases.png"
    if p.exists():
        st.image(str(p), width="stretch")
    for i, fc in enumerate(s.get("failure_cases", []), 1):
        st.markdown(f"**{i}. {fc['model']}**: true *{fc['true']}*, predicted *{fc['predicted']}*. {fc['explanation']}")


def page_report(cfg, seg_method) -> None:
    st.header("10. Download Inspection Report")
    loaded = require_image()
    if loaded is None:
        return
    out = get_outcome(cfg, seg_method)
    enh = st.session_state.get("enhancement")
    rep = build_report_dict(loaded.filename, {"format": loaded.file_format, "mode": loaded.original_mode,
                                              "size_kb": round(loaded.file_size_bytes / 1024, 1), **out.file_info},
                            out.analysis, out.quality, cfg, out.ml, enh.steps_applied if enh else None)
    images = {"Original": loaded.rgb,
              "Segmentation": draw_segmentation_overlay(out.analysis.analysis_rgb, out.analysis.segmentation),
              "Product mask": out.analysis.segmentation.mask,
              "CLAHE": preprocess_pipeline(loaded.rgb, cfg.analysis_max_side)["CLAHE"]}
    if enh:
        images["Enhanced"] = enh.final
    html_text = render_html_report(rep, images)
    st.markdown(f"Status {status_badge(out.quality.status)} · score **{out.quality.overall_score:.1f}** · "
                f"rule label **{out.quality.rule_label}**" + (f" · ML label **{out.ml['label']}**" if out.ml else ""),
                unsafe_allow_html=True)
    stem = Path(loaded.filename).stem
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ HTML report", html_text, file_name=f"{stem}_report.html", mime="text/html", type="primary")
    c2.download_button("⬇️ JSON report", json.dumps(rep, indent=2, default=str), file_name=f"{stem}_report.json",
                       mime="application/json")
    if c3.button("Save to outputs/reports"):
        j, h = save_report(rep, html_text, REPORTS_DIR, stem)
        st.success(f"Saved {h.relative_to(PROJECT_ROOT)} and {j.relative_to(PROJECT_ROOT)}")
    with st.expander("Preview JSON"):
        st.json(rep, expanded=False)
    # The report HTML is generated here; all user-supplied text in it (file name) is HTML-escaped.
    if hasattr(st, "iframe"):
        st.iframe(html_text, height=700)
    else:  # older Streamlit versions
        components.html(html_text, height=700, scrolling=True)


# =====================================================================
def main() -> None:
    page, cfg, seg_method = sidebar()
    idx = PAGES.index(page)
    if idx == 0:
        page_home()
    elif idx == 1:
        page_upload()
    elif idx == 2:
        page_quality(cfg, seg_method)
    elif idx == 3:
        page_dip(cfg, seg_method)
    elif idx == 4:
        page_segmentation(cfg, seg_method)
    elif idx == 5:
        page_classification(cfg, seg_method)
    elif idx == 6:
        page_enhancement(cfg, seg_method)
    elif idx == 7:
        page_comparison(cfg, seg_method)
    elif idx == 8:
        page_dashboard()
    else:
        page_report(cfg, seg_method)


main()
