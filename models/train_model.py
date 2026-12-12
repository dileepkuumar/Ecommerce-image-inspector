"""Train the improved (machine-learning) quality classifiers.

Steps
1. Extract the DIP feature vector for every image in dataset/labels.csv
   (cached in dataset/processed/features.csv; use --refresh to recompute).
2. Split by base product (group split) into train / val / test (70/15/15),
   so no product appears in two splits (prevents leakage).
3. Choose hyper-parameters on the VALIDATION split only.
4. Refit the chosen model on train+val and save it. The TEST split is not
   touched here; it is used only by scripts/run_evaluation.py.

Run from the project root:  python models/train_model.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from config import (DATASET_DIR, DT_MODEL_PATH, FEATURES_CSV, LABELS, LABELS_CSV,  # noqa: E402
                    MODEL_METADATA_PATH, RANDOM_SEED, RF_MODEL_PATH, ensure_directories)
from modules.classification import MLQualityClassifier  # noqa: E402
from modules.evaluation import group_split  # noqa: E402
from modules.feature_extraction import FEATURE_NAMES, extract_dataset_features  # noqa: E402

RF_GRID = {"n_estimators": [200, 400], "max_depth": [None, 14], "min_samples_leaf": [1, 3],
           "max_features": ["sqrt", 0.5]}
DT_GRID = {"max_depth": [4, 6, 8, 12, None], "min_samples_leaf": [1, 3, 5]}


def load_features(refresh: bool = False) -> pd.DataFrame:
    if not LABELS_CSV.exists():
        raise FileNotFoundError(f"{LABELS_CSV} not found. Build the dataset first: python scripts/prepare_dataset.py")
    labels = pd.read_csv(LABELS_CSV)
    required = {"image_id", "filepath", "label", "base_id"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"labels.csv is missing columns: {sorted(missing)}")
    unknown = set(labels["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"labels.csv contains unknown labels: {sorted(unknown)}")
    if labels["label"].isna().any():
        raise ValueError("labels.csv has rows without a label.")

    cached_ok = False
    if FEATURES_CSV.exists() and not refresh:
        feats = pd.read_csv(FEATURES_CSV)
        cached_ok = (set(FEATURE_NAMES) <= set(feats.columns)
                     and set(feats["image_id"]) == set(labels["image_id"]))
        if not cached_ok:
            print("Feature cache is stale (feature set or images changed); recomputing.")
    if not cached_ok:
        print(f"Extracting features for {len(labels)} images ...")
        t = time.time()
        feats = extract_dataset_features(labels, DATASET_DIR)
        print(f"  done in {time.time() - t:.1f} s")
    errors = feats[feats["error"].fillna("") != ""]
    if len(errors):
        print(f"WARNING: {len(errors)} images could not be loaded and are excluded:")
        print(errors[["image_id", "error"]].head(10).to_string(index=False))
    feats = feats[feats["error"].fillna("") == ""]
    keep_cols = ["image_id", "error", "feature_ms"] + FEATURE_NAMES
    # labels.csv also stores width/height as metadata; the measured values win.
    meta = labels.drop(columns=[c for c in keep_cols if c in labels.columns and c != "image_id"])
    df = meta.merge(feats[keep_cols], on="image_id", how="inner")
    df["split"] = group_split(df, "base_id", seed=RANDOM_SEED)
    df.to_csv(FEATURES_CSV, index=False)
    return df


def grid(params: dict):
    keys = list(params)
    for values in itertools.product(*(params[k] for k in keys)):
        yield dict(zip(keys, values))


def select(model_cls, param_grid, X_tr, y_tr, X_val, y_val, fixed: dict):
    results = []
    for p in grid(param_grid):
        model = model_cls(**p, **fixed)
        model.fit(X_tr, y_tr)
        results.append((f1_score(y_val, model.predict(X_val), average="macro"), p))
    results.sort(key=lambda x: -x[0])
    return results[0], results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="recompute cached features")
    args = ap.parse_args()
    ensure_directories()

    df = load_features(args.refresh)
    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    print("\nSplit sizes (images):\n" + counts.to_string())
    for split in ("train", "val", "test"):
        missing = set(LABELS) - set(df.loc[df.split == split, "label"])
        if missing:
            raise ValueError(f"Split '{split}' has no examples of {sorted(missing)}; use more base images.")
    overlap = set(df.loc[df.split == "train", "base_id"]) & set(df.loc[df.split == "test", "base_id"])
    assert not overlap, "Leakage: a base product is in both train and test"

    tr, va = df[df.split == "train"], df[df.split == "val"]
    X_tr, y_tr, X_va, y_va = tr[FEATURE_NAMES], tr["label"], va[FEATURE_NAMES], va["label"]

    print("\nSelecting Random Forest hyper-parameters on the validation split ...")
    (rf_val_f1, rf_params), rf_all = select(RandomForestClassifier, RF_GRID, X_tr, y_tr, X_va, y_va,
                                            {"random_state": RANDOM_SEED, "n_jobs": -1, "class_weight": "balanced"})
    print(f"  best val macro-F1 {rf_val_f1:.3f} with {rf_params}")
    print("Selecting Decision Tree hyper-parameters on the validation split ...")
    (dt_val_f1, dt_params), _ = select(DecisionTreeClassifier, DT_GRID, X_tr, y_tr, X_va, y_va,
                                       {"random_state": RANDOM_SEED, "class_weight": "balanced"})
    print(f"  best val macro-F1 {dt_val_f1:.3f} with {dt_params}")

    trval = df[df.split.isin(["train", "val"])]
    rf = RandomForestClassifier(**rf_params, random_state=RANDOM_SEED, n_jobs=-1, class_weight="balanced")
    rf.fit(trval[FEATURE_NAMES], trval["label"])
    dt = DecisionTreeClassifier(**dt_params, random_state=RANDOM_SEED, class_weight="balanced")
    dt.fit(trval[FEATURE_NAMES], trval["label"])

    common = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "SYNTHETIC (procedurally rendered products, see modules/dataset_builder.py)",
        "split": "group split by base product, 70/15/15, seed 42; final fit on train+val",
        "n_train_plus_val": int(len(trval)),
        "feature_names": FEATURE_NAMES,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
    }
    MLQualityClassifier(rf, FEATURE_NAMES, LABELS, {**common, "display_name": "Random Forest",
                                                    "params": rf_params, "val_f1_macro": rf_val_f1}).save(RF_MODEL_PATH)
    MLQualityClassifier(dt, FEATURE_NAMES, LABELS, {**common, "display_name": "Decision Tree",
                                                    "params": dt_params, "val_f1_macro": dt_val_f1}).save(DT_MODEL_PATH)
    metadata = {**common,
                "random_forest": {"file": RF_MODEL_PATH.name, "params": rf_params, "val_f1_macro": rf_val_f1,
                                  "grid_results": [{"val_f1_macro": s, "params": p} for s, p in rf_all]},
                "decision_tree": {"file": DT_MODEL_PATH.name, "params": dt_params, "val_f1_macro": dt_val_f1},
                "split_counts": {k: {lbl: int(v) for lbl, v in row.items()} for k, row in counts.iterrows()}}
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str))
    imp = pd.Series(rf.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False)
    print("\nTop 10 Random Forest feature importances:\n" + imp.head(10).round(4).to_string())
    print(f"\nSaved {RF_MODEL_PATH.relative_to(PROJECT_ROOT)}, {DT_MODEL_PATH.relative_to(PROJECT_ROOT)}, "
          f"{MODEL_METADATA_PATH.relative_to(PROJECT_ROOT)}")
    print("Test split untouched. Next: python scripts/run_evaluation.py")


if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    main()
