"""Baseline vs improved evaluation on the held-out TEST split, plus DIP benchmarks.

Outputs (outputs/reports, outputs/visualizations):
  evaluation_summary.json          all numbers shown in the Streamlit dashboard
  comparison_metrics.csv           accuracy / precision / recall / macro-F1 / time per approach
  per_class_<approach>.csv         per-class precision, recall, F1
  fp_fn_<approach>.csv             false positives / false negatives per class
  misclassified_test.csv           every wrong test prediction with its features
  segmentation_benchmark.csv       IoU / Dice of Otsu vs border-model vs GrabCut
  enhancement_benchmark.csv        PSNR / SSIM before and after enhancement
  real_world_predictions.csv       weakly-labelled real photo results
  failure_cases.md                 documented failure cases (from real test outputs)
  confusion_*.png, sample_comparisons.png, failure_cases.png, metric_comparison.png

Run from the project root:  python scripts/run_evaluation.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import (DATASET_DIR, DEFAULT_CONFIG, DT_MODEL_PATH, EVAL_SUMMARY_PATH, FEATURES_CSV,  # noqa: E402
                    LABELS, REAL_FEATURES_CSV, REAL_LABELS_CSV, REPORTS_DIR, RF_MODEL_PATH,
                    VISUALIZATIONS_DIR, ensure_directories)
from modules.classification import MLQualityClassifier, RuleBasedClassifier  # noqa: E402
from modules.evaluation import (SHORT, classification_metrics, enhancement_benchmark,  # noqa: E402
                                fp_fn_counts, per_class_frame, plot_confusion_matrix,
                                segmentation_benchmark)
from modules.feature_extraction import FEATURE_NAMES, extract_dataset_features  # noqa: E402
from modules.image_loader import load_image_path  # noqa: E402
from modules.scoring import build_quality_report, detect_defects  # noqa: E402


def timed_predict(fn, frame: pd.DataFrame) -> tuple[np.ndarray, float]:
    t = time.perf_counter()
    pred = fn(frame)
    return np.asarray(pred), (time.perf_counter() - t) * 1000 / max(len(frame), 1)


def explain_failure(row: pd.Series, pred_col: str) -> str:
    f = row[FEATURE_NAMES].to_dict()
    msgs = [d.message for d in detect_defects(f) if d.severity != "minor"]
    params = json.loads(row["params"]) if isinstance(row.get("params"), str) else {}
    kind = params.get("type", row.get("degradation", ""))
    true, pred = row["label"], row[pred_col]
    cause = {
        ("Poor Lighting", "Background Issue"): "A darkened/low-contrast white backdrop looks like a grey backdrop.",
        ("Background Issue", "Poor Lighting"): "A uniform grey or dull backdrop is indistinguishable from an underexposed white one.",
        ("Poor Positioning", "Poor Sharpness"): "Digital zoom also interpolates (blurs) the image, so two defects are present.",
        ("Poor Lighting", "Good Quality"): "Mild overexposure washed out the product without clipping it to pure white.",
        ("Good Quality", "Poor Positioning"): "Segmentation split or missed part of a light-coloured product.",
        ("Good Quality", "Poor Lighting"): "A very light product on white has little contrast even when correctly exposed.",
        ("Poor Lighting", "Poor Sharpness"): "Severe overexposure clipped the product detail to white, so no edges are left to measure.",
        ("Excessive Noise", "Background Issue"): "Impulse noise created Canny edges in the background, which reads as a busy backdrop.",
    }.get((true, pred), "Feature values fall on the wrong side of the learnt/configured boundary.")
    detail = "; ".join(m.rstrip(".") for m in msgs[:2]) if msgs else "no rule fired"
    return f"Degradation: {kind or 'n/a'}. Likely cause: {cause} Measured: {detail}."


def image_grid(rows: pd.DataFrame, titles: list[str], path: Path, ncols: int = 4) -> None:
    n = len(rows)
    if n == 0:
        return
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (_, r), title in zip(axes, rows.iterrows(), titles):
        ax.imshow(load_image_path(DATASET_DIR / r["filepath"]).rgb)
        ax.set_title(title, fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ensure_directories()
    if not FEATURES_CSV.exists():
        raise SystemExit("features.csv not found. Run: python models/train_model.py")
    df = pd.read_csv(FEATURES_CSV)
    if "split" not in df.columns:
        raise SystemExit("features.csv has no split column. Re-run: python models/train_model.py")
    test = df[df.split == "test"].reset_index(drop=True)
    missing = [p for p in test["filepath"].head(20) if not (DATASET_DIR / p).exists()]
    if missing:
        raise SystemExit(f"Dataset images not found (e.g. {missing[0]}). Regenerate them with:\n"
                         "  python scripts/prepare_dataset.py --download-real-world")
    print(f"Test split: {len(test)} images from {test.base_id.nunique()} unseen base products")

    rule = RuleBasedClassifier(DEFAULT_CONFIG)
    rf = MLQualityClassifier.load(RF_MODEL_PATH)
    dt = MLQualityClassifier.load(DT_MODEL_PATH)
    feat_ms = float(test["feature_ms"].mean())

    approaches = {"Rule-based baseline": rule.predict, "Decision Tree": dt.predict, "Random Forest": rf.predict}
    summary: dict = {"test_images": int(len(test)), "test_base_products": int(test.base_id.nunique()),
                     "feature_extraction_ms_per_image": feat_ms, "approaches": {},
                     "dataset_note": "SYNTHETIC test data; NOT real-world performance."}
    rows = []
    for name, fn in approaches.items():
        pred, clf_ms = timed_predict(fn, test)
        col = "pred_" + name.split()[0].lower().replace("-", "")
        test[col] = pred
        m = classification_metrics(test["label"], pred, LABELS)
        slug = name.lower().replace(" ", "_").replace("-", "_")
        per_class_frame(m, LABELS).to_csv(REPORTS_DIR / f"per_class_{slug}.csv", index=False)
        fp_fn_counts(test, col, LABELS).to_csv(REPORTS_DIR / f"fp_fn_{slug}.csv", index=False)
        plot_confusion_matrix(m["confusion_matrix"], LABELS, f"{name} (test, n={len(test)})",
                              VISUALIZATIONS_DIR / f"confusion_{slug}.png")
        summary["approaches"][name] = {k: v for k, v in m.items() if k != "report"} | {
            "per_class": per_class_frame(m, LABELS).to_dict("records"), "classifier_ms_per_image": clf_ms,
            "total_ms_per_image": clf_ms + feat_ms, "pred_column": col}
        rows.append({"approach": name, "accuracy": m["accuracy"], "precision_macro": m["precision_macro"],
                     "recall_macro": m["recall_macro"], "f1_macro": m["f1_macro"],
                     "classifier_ms_per_image": clf_ms, "total_ms_per_image": clf_ms + feat_ms})
        print(f"  {name:22s} acc={m['accuracy']:.3f}  macro-F1={m['f1_macro']:.3f}  "
              f"P={m['precision_macro']:.3f}  R={m['recall_macro']:.3f}  ({clf_ms:.2f} ms/img + {feat_ms:.0f} ms features)")
    comp = pd.DataFrame(rows)
    comp.to_csv(REPORTS_DIR / "comparison_metrics.csv", index=False)

    # bar chart
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    x = np.arange(len(metrics))
    for i, r in comp.iterrows():
        ax.bar(x + (i - 1) * 0.26, [r[m] for m in metrics], 0.26, label=r["approach"])
    ax.set_xticks(x, ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"])
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Baseline vs improved on the synthetic test split")
    fig.tight_layout()
    fig.savefig(VISUALIZATIONS_DIR / "metric_comparison.png", dpi=150)
    plt.close(fig)

    # misclassifications
    wrong = test[(test.pred_rulebased != test.label) | (test.pred_random != test.label)]
    wrong[["image_id", "label", "degradation", "params", "pred_rulebased", "pred_decision", "pred_random"]
          + FEATURE_NAMES].to_csv(REPORTS_DIR / "misclassified_test.csv", index=False)
    summary["where_rf_beats_rule"] = test[(test.pred_random == test.label) & (test.pred_rulebased != test.label)] \
        .groupby("label").size().to_dict()
    summary["where_rule_beats_rf"] = test[(test.pred_random != test.label) & (test.pred_rulebased == test.label)] \
        .groupby("label").size().to_dict()

    # image-level sample comparison (one per class)
    sample = test.groupby("label").sample(1, random_state=3).reset_index(drop=True)
    titles = [f"True: {r.label}\nRule: {r.pred_rulebased}\nRF: {r.pred_random}" for r in sample.itertuples()]
    image_grid(sample, titles, VISUALIZATIONS_DIR / "sample_comparisons.png")
    summary["sample_comparisons"] = sample[["image_id", "filepath", "label", "pred_rulebased", "pred_random"]].to_dict("records")

    # failure cases: real test outputs (RF errors first, then baseline errors)
    rf_fail = test[test.pred_random != test.label].assign(model="Random Forest", pred=lambda d: d.pred_random)
    rule_fail = test[test.pred_rulebased != test.label].assign(model="Rule-based baseline", pred=lambda d: d.pred_rulebased)
    rule_fail = rule_fail.drop_duplicates(subset=["label", "pred"])
    fails = pd.concat([rf_fail, rule_fail]).drop_duplicates("image_id").head(8).reset_index(drop=True)
    fail_records = []
    for _, r in fails.iterrows():
        col = "pred_random" if r.model == "Random Forest" else "pred_rulebased"
        fail_records.append({"image_id": r.image_id, "filepath": r.filepath, "model": r.model, "true": r.label,
                             "predicted": r[col], "explanation": explain_failure(r, col)})
    image_grid(fails, [f"{d['model']}\nTrue: {d['true']}\nPred: {d['predicted']}" for d in fail_records],
               VISUALIZATIONS_DIR / "failure_cases.png")
    summary["failure_cases"] = fail_records

    # segmentation benchmark against ground-truth masks
    print("Segmentation benchmark (Otsu vs border model vs GrabCut) ...")
    seg = segmentation_benchmark(test, DATASET_DIR)
    seg.to_csv(REPORTS_DIR / "segmentation_benchmark.csv", index=False)
    seg_summary = seg.groupby("method")[["iou", "dice", "time_ms"]].mean()
    seg_by_label = seg.pivot_table(index="label", columns="method", values="iou", aggfunc="mean")
    summary["segmentation"] = {"overall": seg_summary.round(4).to_dict("index"),
                               "iou_by_label": seg_by_label.round(4).to_dict("index")}
    print(seg_summary.round(3).to_string())

    # enhancement benchmark against clean references
    print("Enhancement benchmark (PSNR/SSIM vs clean reference) ...")
    enh_rows = test[test.label.isin(["Excessive Noise", "Poor Lighting", "Poor Sharpness"])]
    enh = enhancement_benchmark(enh_rows, DATASET_DIR, df)
    enh.to_csv(REPORTS_DIR / "enhancement_benchmark.csv", index=False)
    enh_summary = enh.groupby("label")[["psnr_before", "psnr_after", "ssim_before", "ssim_after"]].mean()
    summary["enhancement"] = enh_summary.round(4).to_dict("index")
    print(enh_summary.round(3).to_string())

    # real-world weakly labelled check
    if REAL_LABELS_CSV.exists():
        real = pd.read_csv(REAL_LABELS_CSV)
        if REAL_FEATURES_CSV.exists():
            rf_cache = pd.read_csv(REAL_FEATURES_CSV)
            ok = set(FEATURE_NAMES) <= set(rf_cache.columns) and set(rf_cache.image_id) == set(real.image_id)
        else:
            ok = False
        if not ok:
            print(f"Extracting features for {len(real)} real-world photos ...")
            feats = extract_dataset_features(real, DATASET_DIR)
            rf_cache = real.merge(feats, on="image_id")
            rf_cache.to_csv(REAL_FEATURES_CSV, index=False)
        rw = rf_cache[rf_cache["error"].fillna("") == ""].copy()
        reports = [build_quality_report(r) for r in rw[FEATURE_NAMES].to_dict("records")]
        rw["status"] = [r.status for r in reports]
        rw["score"] = [r.overall_score for r in reports]
        rw["rule_label"] = [r.rule_label for r in reports]
        rw["background_defect"] = [any(d.category == "background" for d in r.defects if d.severity != "minor")
                                   for r in reports]
        rw["rf_label"] = rf.predict(rw)
        # Same photos with the resolution requirement switched off, to see the next defect in line
        cfg_nores = DEFAULT_CONFIG.updated(min_width=1, min_height=1)
        rw["rule_label_ignoring_resolution"] = [build_quality_report(r, cfg_nores).rule_label
                                                for r in rw[FEATURE_NAMES].to_dict("records")]
        rw[["image_id", "filepath", "garment_class", "status", "score", "rule_label",
            "rule_label_ignoring_resolution", "background_defect", "rf_label"]].to_csv(
            REPORTS_DIR / "real_world_predictions.csv", index=False)
        summary["real_world"] = {
            "n": int(len(rw)), "source": "clothing-dataset-small (CC0), weak label 'non-compliant background'",
            "fail_rate": float((rw.status == "FAIL").mean()),
            "background_defect_rate": float(rw.background_defect.mean()),
            "mean_score": float(rw.score.mean()),
            "rule_label_counts": rw.rule_label.value_counts().to_dict(),
            "rule_label_ignoring_resolution_counts": rw.rule_label_ignoring_resolution.value_counts().to_dict(),
            "rf_label_counts": rw.rf_label.value_counts().to_dict(),
            "rf_predicted_good_rate": float((rw.rf_label == "Good Quality").mean()),
        }
        print(f"Real-world photos: FAIL {summary['real_world']['fail_rate']:.1%}, "
              f"background defect flagged {summary['real_world']['background_defect_rate']:.1%}, "
              f"RF predicted Good {summary['real_world']['rf_predicted_good_rate']:.1%}")

    # failure case write-up
    lines = ["# Documented failure cases", "",
             "Generated by `scripts/run_evaluation.py` from REAL outputs on the held-out synthetic test split.",
             "Image grid: `outputs/visualizations/failure_cases.png`.", ""]
    for i, d in enumerate(fail_records, 1):
        lines += [f"## {i}. {d['image_id']} ({d['model']})", f"- True label: **{d['true']}**",
                  f"- Predicted: **{d['predicted']}**", f"- {d['explanation']}", ""]
    if "real_world" in summary:
        rwsum = summary["real_world"]
        lines += ["## Real-world photos (external check)",
                  f"- {rwsum['n']} real garment photos on floors/beds/walls (expected: non-compliant).",
                  f"- Inspector FAIL rate: {rwsum['fail_rate']:.1%}; background defect flagged: {rwsum['background_defect_rate']:.1%}.",
                  f"- Random Forest labelled {rwsum['rf_predicted_good_rate']:.1%} of them 'Good Quality' "
                  "(domain shift: trained on synthetic renders only).", ""]
    (REPORTS_DIR / "failure_cases.md").write_text("\n".join(lines))

    EVAL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote {EVAL_SUMMARY_PATH.relative_to(PROJECT_ROOT)} and figures in "
          f"{VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
