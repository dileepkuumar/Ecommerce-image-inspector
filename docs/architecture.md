# Architecture

![Pipeline](architecture.png)

## Processing pipeline

```
Input image ─► 1 Acquisition ─► 2 Preprocessing ─► 3 Quality metrics ─┐
                                                 └► 4 Segmentation ─► 5 Background & positioning
                                                                          │
                     6 Feature vector (36 DIP features) ◄─────────────────┘
                          │                         │
                 7a Rule-based baseline     7b Random Forest / Decision Tree
                          └──────────► 8 Score + defects + recommendations ─► 9 UI / report
Optional: enhancement (gamma, NL-means/median, CLAHE, unsharp mask) ─► re-inspection
```

| Stage | Module | DIP / ML operations |
|---|---|---|
| 1 Acquisition | `modules/image_loader.py` | Two-pass Pillow decode (verify + load), format whitelist (JPG/PNG/WEBP), EXIF orientation, grey/RGBA/16-bit → RGB, integrity checks (tiny, aspect ratio, blank) |
| 2 Preprocessing | `modules/preprocessing.py` | Aspect-preserving resize (INTER_AREA, never upscaled), RGB→grey, RGB→HSV, min-max normalisation, histogram equalisation (Y channel), CLAHE (L channel), Gaussian and median filtering, Laplacian sharpening, unsharp mask |
| 3 Quality metrics | `modules/quality_metrics.py` | Laplacian variance (global and top-25% tiles), contrast-normalised sharpness, Tenengrad, Canny edge density, brightness/contrast/clipping on the product region, p1-p99 dynamic range, Immerkær noise estimate (edges excluded), Haar-wavelet MAD noise estimate, impulse-noise ratio, resolution |
| 4 Segmentation | `modules/segmentation.py` | Border background colour model in CIELAB, colour-distance map, Gaussian smoothing, Otsu threshold, erosion/dilation, opening/closing, hole filling, connected components, contours, bounding box, centroid; grey-level Otsu baseline; optional GrabCut |
| 5 Background & positioning | `modules/background_analysis.py` | HSV whiteness/neutral ratio, saturation, background texture (std), Canny clutter density, bbox fill ratio, centre offset, border contact, region count |
| 6 Features | `modules/feature_extraction.py` | 36 named features, shared by every approach |
| 7a Baseline | `modules/classification.py`, `modules/scoring.py` | Fixed thresholds from `config.py` + priority order |
| 7b Improved | `modules/classification.py`, `models/train_model.py` | Random Forest (and Decision Tree) on the same features |
| 8 Decision | `modules/scoring.py` | 0-100 weighted score, PASS/FAIL, defects, reasons, recommendations |
| 9 Output | `app.py`, `modules/report_generator.py` | Streamlit UI (10 sections), HTML/JSON report |
| Enhancement | `modules/image_enhancement.py` | Gamma exposure correction, non-local means or median denoising, CLAHE, unsharp mask, PSNR/SSIM |
| Evaluation | `modules/evaluation.py`, `scripts/run_evaluation.py` | Group split, accuracy/P/R/F1, confusion matrices, FP/FN, IoU/Dice, PSNR/SSIM, timing, failure cases |

## Data flow and files

```
scripts/prepare_dataset.py ──► dataset/synthetic/{images,masks,reference}, dataset/labels.csv,
                                dataset/raw/real_world + labels_real_world.csv, dataset/samples
models/train_model.py      ──► dataset/processed/features.csv (+ split), models/*.joblib, model_metadata.json
scripts/run_evaluation.py  ──► outputs/reports/*.csv|json|md, outputs/visualizations/*.png
scripts/make_figures.py    ──► docs/architecture.png, outputs/visualizations/dip_stages_*.png,
                                outputs/reports/sample_inspection_report.html|json
app.py                     ──► interactive inspection, downloads, outputs/reports/<image>_report.*
```

## Design decisions

* **One feature extractor for everything.** The rules, the score and the ML models all read the same 36
  features, so the baseline-vs-improved comparison measures the decision method, not different inputs.
* **Analysis copy at max 640 px, never upscaled.** Sharpness and noise measurements depend on scale;
  upscaling would hide low resolution and fake blur. Resolution is always reported for the original size.
* **Product-region measurements.** Brightness and clipping are measured on the segmented product, because a
  compliant white background would otherwise make every image look "bright".
* **Contrast-normalised sharpness.** Laplacian variance scales with the square of image gain, so dark or
  low-contrast images look blurred. Dividing by grey variance removes this (verified by a unit test).
* **Configurable thresholds.** `config.InspectionConfig` holds every threshold and weight; the Streamlit
  sidebar overrides the key ones live.
