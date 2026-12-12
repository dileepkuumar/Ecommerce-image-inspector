"""Evaluation utilities: leakage-free splitting, metrics, confusion matrices,
segmentation and enhancement benchmarks, failure-case extraction."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score)

from config import DEFAULT_CONFIG, InspectionConfig  # noqa: E402

SHORT = {"Good Quality": "Good", "Poor Sharpness": "Sharpness", "Low Resolution": "Low res",
         "Poor Lighting": "Lighting", "Excessive Noise": "Noise", "Background Issue": "Background",
         "Poor Positioning": "Positioning"}


def group_split(df: pd.DataFrame, group_col: str = "base_id", fractions=(0.70, 0.15, 0.15),
                seed: int = 42) -> pd.Series:
    """Assign train/val/test by GROUP so all variants of one base product stay together.

    Without this, the "Good" and "Blurred" versions of the same product could
    land in train and test respectively and leak information.
    """
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    groups = np.array(sorted(df[group_col].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    assign = {g: "train" for g in groups[:n_train]}
    assign.update({g: "val" for g in groups[n_train:n_train + n_val]})
    assign.update({g: "test" for g in groups[n_train + n_val:]})
    return df[group_col].map(assign)


def classification_metrics(y_true, y_pred, labels: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "n": int(len(y_true)),
    }


def per_class_frame(metrics: dict, labels: list[str]) -> pd.DataFrame:
    rep = metrics["report"]
    return pd.DataFrame([{"class": c, "precision": rep[c]["precision"], "recall": rep[c]["recall"],
                          "f1": rep[c]["f1-score"], "support": int(rep[c]["support"])} for c in labels])


def plot_confusion_matrix(cm, labels: list[str], title: str, path: Path | None = None):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    short = [SHORT.get(lbl, lbl) for lbl in labels]
    ax.set_xticks(range(len(labels)), short, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), short)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if norm[i, j] > 0.55 else "black", fontsize=9)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def errors_table(df: pd.DataFrame, pred_col: str, label_col: str = "label") -> pd.DataFrame:
    """Misclassified rows, with false-negative (missed true class) and false-positive (wrong predicted class)."""
    wrong = df[df[pred_col] != df[label_col]].copy()
    wrong["false_negative_for"] = wrong[label_col]
    wrong["false_positive_for"] = wrong[pred_col]
    return wrong


def fp_fn_counts(df: pd.DataFrame, pred_col: str, labels: list[str], label_col: str = "label") -> pd.DataFrame:
    rows = []
    for c in labels:
        tp = int(((df[label_col] == c) & (df[pred_col] == c)).sum())
        fp = int(((df[label_col] != c) & (df[pred_col] == c)).sum())
        fn = int(((df[label_col] == c) & (df[pred_col] != c)).sum())
        rows.append({"class": c, "TP": tp, "FP": fp, "FN": fn})
    return pd.DataFrame(rows)


def segmentation_benchmark(rows: pd.DataFrame, base_dir: Path, methods=("otsu", "border", "grabcut"),
                           cfg: InspectionConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """IoU / Dice of each segmentation method against synthetic ground-truth masks."""
    from modules.image_loader import load_image_path
    from modules.preprocessing import resize_keep_aspect
    from modules.segmentation import dice, iou, segment_product

    out = []
    for r in rows.itertuples():
        rgb = load_image_path(base_dir / r.filepath).rgb
        gt = cv2.imread(str(base_dir / r.mask_path), cv2.IMREAD_GRAYSCALE)
        rgb_a, _ = resize_keep_aspect(rgb, cfg.analysis_max_side)
        gt_a = cv2.resize(gt, (rgb_a.shape[1], rgb_a.shape[0]), interpolation=cv2.INTER_NEAREST)
        for m in methods:
            t = time.perf_counter()
            seg = segment_product(rgb_a, m, cfg)
            ms = (time.perf_counter() - t) * 1000
            out.append({"image_id": r.image_id, "label": r.label, "method": m, "iou": iou(seg.mask, gt_a),
                        "dice": dice(seg.mask, gt_a), "time_ms": ms})
    return pd.DataFrame(out)


def enhancement_benchmark(rows: pd.DataFrame, base_dir: Path, features: pd.DataFrame) -> pd.DataFrame:
    """PSNR/SSIM of degraded vs clean reference, before and after adaptive enhancement."""
    from modules.image_enhancement import compare_images, enhance_image
    from modules.image_loader import load_image_path

    feats = features.set_index("image_id")
    out = []
    for r in rows.itertuples():
        deg = load_image_path(base_dir / r.filepath).rgb
        ref = load_image_path(base_dir / r.reference_path).rgb
        if deg.shape != ref.shape:
            continue
        f = feats.loc[r.image_id].to_dict()
        enh = enhance_image(deg, f).final
        before, after = compare_images(ref, deg), compare_images(ref, enh)
        out.append({"image_id": r.image_id, "label": r.label, "degradation_params": r.params,
                    "psnr_before": before["psnr_db"], "psnr_after": after["psnr_db"],
                    "ssim_before": before["ssim"], "ssim_after": after["ssim"]})
    return pd.DataFrame(out)
