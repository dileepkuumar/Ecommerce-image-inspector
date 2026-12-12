"""Build the labelled synthetic dataset and (optionally) the real-world check set.

Examples (run from the project root):
    python scripts/prepare_dataset.py                       # synthetic only
    python scripts/prepare_dataset.py --download-real-world # + real photos via git clone
    python scripts/prepare_dataset.py --real-world-source ~/Downloads/clothing-dataset-small
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402

from config import (LABELS_CSV, RANDOM_SEED, RAW_DIR, REAL_LABELS_CSV, SAMPLES_DIR,  # noqa: E402
                    SYNTHETIC_DIR, ensure_directories)
from modules.dataset_builder import build_dataset, prepare_real_world_set  # noqa: E402

REAL_WORLD_REPO = "https://github.com/alexeygrigorev/clothing-dataset-small.git"


def copy_samples(df, real_df=None) -> None:
    """Two example images per class for the Streamlit demo (+ 2 real photos).

    Samples are taken from the TEST split (same group split as training), so
    the demo never shows the classifier an image it was trained on.
    """
    from modules.evaluation import group_split
    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True)
    test = df[group_split(df, "base_id", seed=RANDOM_SEED) == "test"]
    for label, group in test.groupby("label"):
        for _, row in group.sample(2, random_state=RANDOM_SEED + len(label)).iterrows():
            src = LABELS_CSV.parent / row["filepath"]
            name = f"{label.lower().replace(' ', '_')}__{row['image_id']}.jpg"
            shutil.copy2(src, SAMPLES_DIR / name)
    if real_df is not None and len(real_df):
        for _, row in real_df.head(2).iterrows():
            src = REAL_LABELS_CSV.parent / row["filepath"]
            shutil.copy2(src, SAMPLES_DIR / f"real_photo__{Path(row['filepath']).name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-bases", type=int, default=180, help="number of rendered base products")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR / "clean_products",
                    help="optional folder of YOUR clean white-background product photos")
    ap.add_argument("--real-world-source", type=Path, default=None,
                    help="folder containing clothing-dataset-small (or any real photos)")
    ap.add_argument("--download-real-world", action="store_true", help="git clone the CC0 clothing dataset")
    ap.add_argument("--n-real", type=int, default=300)
    args = ap.parse_args()

    ensure_directories()
    print(f"OpenCV {cv2.__version__}. Rendering {args.n_bases} synthetic base products (seed={args.seed})...")
    df = build_dataset(SYNTHETIC_DIR, LABELS_CSV, n_bases=args.n_bases, seed=args.seed, raw_dir=args.raw_dir)
    print(f"Synthetic dataset: {len(df)} images -> {LABELS_CSV.relative_to(PROJECT_ROOT)}")
    print(df["label"].value_counts().to_string())

    real_df = None
    source = args.real_world_source
    tmp = None
    if source is None and args.download_real_world:
        tmp = Path(tempfile.mkdtemp())
        print(f"Cloning {REAL_WORLD_REPO} ...")
        result = subprocess.run(["git", "clone", "--depth", "1", REAL_WORLD_REPO, str(tmp / "clothing")],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Could not download the real-world set: {result.stderr.strip()}")
        else:
            source = tmp / "clothing"
    if source is not None:
        real_df = prepare_real_world_set(source.expanduser(), RAW_DIR / "real_world", REAL_LABELS_CSV,
                                         n_images=args.n_real, seed=args.seed)
        print(f"Real-world check set: {len(real_df)} images -> {REAL_LABELS_CSV.relative_to(PROJECT_ROOT)}")
    elif REAL_LABELS_CSV.exists():
        import pandas as pd
        real_df = pd.read_csv(REAL_LABELS_CSV)
        print(f"Keeping existing real-world set ({len(real_df)} images).")
    else:
        print("No real-world set prepared (use --download-real-world or --real-world-source).")
    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)

    copy_samples(df, real_df)
    print(f"Demo samples copied to {SAMPLES_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
