# Limitations and failure cases

## Data
* **Synthetic training and test data.** Rendered products are simpler than real photographs (no reflections,
  fine fabric detail, real lens/sensor behaviour). The 0.98 macro-F1 of the Random Forest is an upper bound on
  clean synthetic data, **not** real-world accuracy.
* **One defect per image.** Real photos often combine defects (dark AND noisy AND cluttered). The single-label
  classifiers report the dominant one; the multi-label defect list in the report is more informative.
* **Weak real-world labels.** The 300 real photos only carry the expected outcome "non-compliant background";
  other defects in them are unlabelled. They are 400 px wide, below the 500 px demo minimum.
* **Domain shift.** The ML models never saw real photos. On the real set they predict "Low Resolution" for all
  300 because width is a strong feature. Collecting and labelling real marketplace photos is the most valuable
  next step.

## Method
* **Classical segmentation assumes a uniform background that dominates the border.** It can fail on cluttered or
  textured backgrounds, when the product colour matches the background (white product on white), and when the
  product fills or touches most of the border. Positioning checks are then unreliable (flagged as a minor
  "segmentation failed" defect).
* **Grey backdrop vs underexposure.** A uniform mid-grey backdrop and an underexposed white backdrop produce very
  similar measurements. The rules confuse them; the Random Forest separates most cases using product contrast.
* **Digital zoom creates two defects.** A zoomed-in product is both badly positioned and interpolation-blurred.
* **Mild overexposure** that washes the product out without clipping to 255 can pass the brightness checks.
* **Thresholds are demonstration values** calibrated on the synthetic training split. They are not taken from,
  and do not certify compliance with, any real marketplace policy.
* **Noise vs texture.** Very fine product texture (knitwear, glitter) raises the noise estimates; impulse noise
  can create background edges that look like clutter.

## Enhancement
* Enhancement improves visual quality of mild defects but **cannot reconstruct missing detail**: on blurred test
  images PSNR does not improve (29.8 → 29.3 dB). Upscaling cannot fix low resolution. Enhancement should be used
  to fix a re-shoot candidate, not to hide defects.
* Without a clean reference, PSNR/SSIM between the upload and its enhanced version only measure how much the
  image changed.

## Documented failure cases (from the held-out test outputs)
The full, regenerated list with images is in `outputs/reports/failure_cases.md` and
`outputs/visualizations/failure_cases.png`. Representative cases from the seed-42 run:

1. **Random Forest: Poor Lighting predicted as Good Quality.** Mild overexposure (γ ≈ 0.4) washed out the
   product without clipping it to white.
2. **Random Forest: Good Quality predicted as Poor Lighting.** A very light product on a white background has
   low contrast (grey std 14.5, range 58) even though it is correctly exposed.
3. **Random Forest and rules: Poor Positioning predicted as Poor Sharpness.** Digital zoom (×1.5-3.5) also blurs
   the image through interpolation; normalised sharpness fell below the threshold.
4. **Rules: Background Issue predicted as Poor Lighting.** A uniform grey backdrop gives low contrast and a
   neutral background, exactly like an underexposed white backdrop.
5. **Rules: Poor Lighting predicted as Poor Sharpness.** Severe overexposure clipped the product detail, so no
   edges were left (normalised sharpness ≈ 0).
6. **Rules: Poor Lighting predicted as Good Quality.** No rule fired for a mildly overexposed product.
7. **Rules: Excessive Noise predicted as Background Issue.** Salt-and-pepper impulses below the impulse threshold
   created Canny edges in the background (edge density 0.066), read as clutter.

## Future improvements
* Collect and label real marketplace photos (multi-label), and evaluate per defect.
* Learned segmentation (e.g. a U-Net or SAM-style model) as an optional path with the classical fallback kept.
* CNN/ViT image embeddings as extra features, compared with the 36 handcrafted features.
* Multi-label classification (one binary classifier per defect) instead of a single dominant label.
* Calibrated probabilities and per-marketplace threshold profiles loaded from configuration files.
