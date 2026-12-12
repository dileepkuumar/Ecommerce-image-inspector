# E-Commerce Image Quality Inspector

**Project 056: Automated E-commerce Image Quality and Compliance Inspector**
Digital Image Processing · Computer Vision · Machine Learning (B.Tech DIP course project)

An end-to-end system that inspects a product photo, measures its quality with classical DIP operators, segments
the product from the background, checks configurable marketplace-style rules, classifies the dominant defect
with a rule-based baseline and a Random Forest, and produces a 0-100 score, PASS/FAIL, reasons, improvement
suggestions and a downloadable report. A 10-section Streamlit app shows every intermediate image.

> The thresholds are **configurable demonstration rules**. The project does not claim compliance with Amazon,
> Flipkart or any other marketplace policy, and the score is a project-specific score, not a validated one.

---

## 1. Problem statement
Online marketplaces reject or down-rank product images that are blurred, low-resolution, badly lit, noisy, shot on
distracting backgrounds or badly framed. Checking thousands of uploads by hand is slow and inconsistent. This
project builds an automatic inspector whose decisions are explainable through measured image properties.

## 2. Objectives
* Detect blur, low resolution, poor brightness/contrast, excessive noise, non-white or cluttered backgrounds,
  off-centre / cropped / too-small / too-large products and extra foreground regions.
* Show what each DIP operation contributes (intermediate images for every stage).
* Compare a rule-based baseline with an ML classifier on the same held-out test set, using the same features.
* Report honest metrics, failure cases and limitations; never present synthetic results as real-world results.

## 3. Technology stack
Python 3.11/3.12 (tested on 3.12 and 3.13) · OpenCV · NumPy · Pillow · scikit-image (PSNR/SSIM) ·
scikit-learn · pandas · Matplotlib · Streamlit · pytest. No deep-learning framework is needed.

## 4. Installation (macOS)

```bash
# 1. Go to the project folder
cd ecommerce-image-inspector

# 2. Create and activate a virtual environment (Python 3.12 recommended)
python3.12 -m venv .venv          # or: python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `python3.12` is missing: `brew install python@3.12`.

## 5. Quick start (trained model and results are already included)

```bash
streamlit run app.py
```

The browser opens at http://localhost:8501. Go to **2. Upload Image**, upload a JPG/PNG/WEBP or load one of the
sample images, then walk through sections 3-10.

Command-line inspection:
```bash
python models/predict.py dataset/samples/*.jpg
python models/predict.py path/to/photo.jpg --save-report      # writes outputs/reports/<name>_report.html
```

## 6. Rebuild everything from scratch (reproducible, seed 42)

```bash
python scripts/prepare_dataset.py --download-real-world   # synthetic dataset + 300 real photos (git clone, ~45 s)
python models/train_model.py                              # features + group split + RF/DT training (~1.5 min)
python scripts/run_evaluation.py                          # test-set metrics, benchmarks, failure cases (~2 min)
python scripts/make_figures.py                            # architecture diagram, DIP figures, sample report
python -m pytest tests -q                                 # 57 automated tests
streamlit run app.py
```

`prepare_dataset.py` without `--download-real-world` builds only the synthetic set (no network needed). If you
already have *clothing-dataset-small*, pass `--real-world-source /path/to/it`. To add your own clean
white-background product photos as base images, put them in `dataset/raw/clean_products/` before running it.

If the shipped model was trained with a different scikit-learn version than yours, the app shows a warning;
re-run `python models/train_model.py`.

## 7. Dataset preparation
* **Synthetic labelled dataset (training + testing):** 180 procedurally rendered products (8 shapes, shading,
  textures, labels, soft shadow) on near-white backgrounds. Each base produces one image per class: Good Quality,
  Poor Sharpness, Low Resolution, Poor Lighting, Excessive Noise, Background Issue, Poor Positioning (1,260
  images). Clean references and exact ground-truth masks are saved, which enables segmentation IoU and
  restoration PSNR/SSIM. **It is synthetic; its limitations are listed in `docs/limitations.md`.**
* **Real-world check set:** 300 CC0 photos from *clothing-dataset-small* (garments on floors, beds and walls),
  weakly labelled "non-compliant background". Never used for training.
* `dataset/labels.csv` columns: `image_id, filepath, mask_path, reference_path, label, base_id, source,
  product_shape, degradation, params, width, height`.

## 8. Project architecture

![Architecture](docs/architecture.png)

```
ecommerce-image-inspector/
├── app.py                     Streamlit UI (10 sections)
├── config.py                  paths, labels, all thresholds and score weights
├── requirements.txt
├── modules/
│   ├── image_loader.py        loading, format validation, corruption handling, RGB conversion, integrity
│   ├── preprocessing.py       resize, grey, HSV, normalise, hist-eq, CLAHE, Gaussian, median, sharpen
│   ├── quality_metrics.py     sharpness, brightness, contrast, noise, resolution
│   ├── segmentation.py        border colour model / Otsu / GrabCut, morphology, components, contours, IoU
│   ├── background_analysis.py background whiteness, texture, clutter; product positioning
│   ├── feature_extraction.py  36-feature vector + dataset feature extraction
│   ├── scoring.py             defect checks, 0-100 score, PASS/FAIL, recommendations
│   ├── classification.py      rule-based baseline + ML classifier wrapper
│   ├── image_enhancement.py   exposure, denoise, CLAHE, unsharp mask, PSNR/SSIM
│   ├── evaluation.py          group split, metrics, confusion matrices, benchmarks
│   ├── report_generator.py    JSON + HTML inspection report
│   ├── inspector.py           end-to-end inspection of one image
│   └── dataset_builder.py     synthetic renderer, degradations, real-world set
├── models/
│   ├── train_model.py         training with validation-based model selection
│   ├── predict.py             command-line inspection
│   └── *.joblib, model_metadata.json
├── scripts/
│   ├── prepare_dataset.py, run_evaluation.py, make_figures.py
├── dataset/  raw/  processed/  synthetic/  samples/  labels.csv  labels_real_world.csv
├── outputs/  processed_images/  reports/  visualizations/
├── tests/    57 pytest tests
└── docs/     architecture.md (+ .png), methodology.md, limitations.md
```

## 9. Processing pipeline
Input → acquisition & validation → preprocessing (analysis copy ≤ 640 px, never upscaled) → quality metrics
→ segmentation → background & positioning analysis → 36-feature vector → rule baseline / Random Forest →
score, defects, reasons, recommendations → UI and report. Optional enhancement re-inspects the enhanced image.

## 10. DIP techniques used
| Category | Techniques |
|---|---|
| Point operations | min-max normalisation, gamma correction, intensity statistics, clipping analysis |
| Histogram | global equalisation (Y channel), CLAHE (L channel), histograms before/after |
| Colour spaces | RGB→grey, RGB→HSV (whiteness, saturation), RGB→CIELAB (ΔE colour distance), YCrCb |
| Spatial filtering | Gaussian, median, Laplacian sharpening, unsharp masking, Sobel, Laplacian |
| Restoration | non-local means denoising, median filtering for impulse noise |
| Quality measures | tile Laplacian variance, contrast-normalised sharpness, Tenengrad, Immerkær noise, Haar-wavelet MAD noise, impulse ratio |
| Edges | Canny (clutter density), Sobel (edge exclusion for noise estimation) |
| Segmentation | border background model, Otsu thresholding, GrabCut |
| Morphology | erosion, dilation, opening, closing, hole filling |
| Region analysis | connected components, contours, bounding box, centroid/moments, fill ratio, border contact |
| Metrics | IoU, Dice, PSNR, SSIM |

## 11. Machine-learning methodology
* Same 36 features for every approach.
* **Baseline:** fixed thresholds (`config.py`) + priority order.
* **Improved:** Random Forest (`class_weight="balanced"`); **alternative:** Decision Tree.
* **Group split by base product** (70/15/15) prevents leakage between variants of the same product.
* Hyper-parameters chosen on the validation split only; final fit on train+val; test split used once, by
  `scripts/run_evaluation.py`.

## 12. Evaluation methodology and results
All approaches use the **same held-out test split** (189 images, 27 unseen products). Full outputs are in
`outputs/reports/` and the **Evaluation Dashboard** section of the app.

| Approach (synthetic test split) | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| Rule-based baseline | 0.878 | 0.888 | 0.878 | 0.875 |
| Decision Tree | 0.952 | 0.955 | 0.952 | 0.952 |
| Random Forest | 0.984 | 0.984 | 0.984 | 0.984 |

* Segmentation IoU vs ground truth: Otsu 0.867, border model 0.888, GrabCut 0.887 (border model 0.77 vs Otsu
  0.52 on non-white backgrounds).
* Enhancement vs clean reference: noise PSNR 22.0 → 29.7 dB (SSIM 0.37 → 0.90); lighting 10.1 → 12.0 dB;
  blur shows no gain (enhancement cannot restore lost detail).
* Real photos: 100% rejected, background defect flagged in 99.3%.
* Feature extraction ≈ 50 ms per image; classification < 1 ms.

**These are synthetic-data results, not real-world performance.** Failure cases: `docs/limitations.md` and
`outputs/reports/failure_cases.md`.

## 13. Running in Google Colab
```python
!git clone <your-repo-url> && %cd ecommerce-image-inspector
!pip install -q -r requirements.txt
!python scripts/prepare_dataset.py --download-real-world
!python models/train_model.py && python scripts/run_evaluation.py && python -m pytest tests -q
```
The scripts, tests and CLI work in Colab. The Streamlit UI is meant to run locally (Colab needs a tunnel for it).

## 14. Limitations
Synthetic training data, one defect per image, weakly labelled real-world set, classical segmentation that
assumes a uniform background, demonstration thresholds, and enhancement that cannot recover missing detail.
Details: `docs/limitations.md`.

## 15. Future improvements
Real labelled marketplace photos, multi-label classification, optional learned segmentation with the classical
fallback, CNN/ViT embeddings compared against the handcrafted features, per-marketplace threshold profiles.
