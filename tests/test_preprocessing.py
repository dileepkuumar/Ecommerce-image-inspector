import cv2
import numpy as np

from modules.preprocessing import (apply_clahe, gaussian_denoise, histogram_equalization, median_denoise,
                                   normalize_intensity, preprocess_pipeline, resize_keep_aspect, sharpen,
                                   to_gray, to_hsv, unsharp_mask)
from modules.quality_metrics import impulse_noise_ratio, laplacian_variance


def test_resize_keeps_aspect_and_never_upscales_by_default():
    img = np.zeros((400, 1000, 3), np.uint8)
    out, s = resize_keep_aspect(img, 500)
    assert out.shape[:2] == (200, 500) and abs(s - 0.5) < 1e-9
    small = np.zeros((100, 50, 3), np.uint8)
    out, s = resize_keep_aspect(small, 640)
    assert out.shape == small.shape and s == 1.0
    out, s = resize_keep_aspect(small, 640, upscale=True)
    assert out.shape[:2] == (640, 320)


def test_colour_conversions(product):
    rgb, _ = product
    assert to_gray(rgb).shape == rgb.shape[:2]
    hsv = to_hsv(rgb)
    assert hsv.shape == rgb.shape and hsv[..., 0].max() <= 179


def test_normalize_stretches_to_full_range():
    img = np.linspace(100, 150, 100 * 100).reshape(100, 100).astype(np.uint8)
    out = normalize_intensity(img)
    assert out.min() == 0 and out.max() == 255


def test_equalization_and_clahe_increase_contrast_of_flat_image(product):
    rgb, _ = product
    dull = cv2.convertScaleAbs(rgb, alpha=0.3, beta=120)
    g0 = to_gray(dull).std()
    assert to_gray(histogram_equalization(dull)).std() > g0
    assert to_gray(apply_clahe(dull, clip_limit=3.0)).std() > g0
    assert apply_clahe(dull).shape == dull.shape


def test_median_removes_salt_and_pepper(product, rng):
    rgb, _ = product
    noisy = rgb.copy()
    u = rng.random(rgb.shape[:2])
    noisy[u < 0.02] = 0
    noisy[u > 0.98] = 255
    before = impulse_noise_ratio(to_gray(noisy))
    after = impulse_noise_ratio(to_gray(median_denoise(noisy, 3)))
    assert before > 0.01 and after < before / 5


def test_gaussian_blur_and_sharpen_change_laplacian_variance(product):
    rgb, _ = product
    g = to_gray(rgb)
    assert laplacian_variance(to_gray(gaussian_denoise(rgb, 7))) < laplacian_variance(g)
    assert laplacian_variance(to_gray(sharpen(rgb, 1.0))) > laplacian_variance(g)
    assert laplacian_variance(to_gray(unsharp_mask(rgb))) > laplacian_variance(g)


def test_pipeline_returns_all_stages(product):
    stages = preprocess_pipeline(product[0], 320)
    for k in ["Resized", "Grayscale", "HSV (as RGB view)", "Normalized", "Histogram equalized", "CLAHE",
              "Gaussian blur", "Median filter", "Sharpened"]:
        assert k in stages
    assert max(stages["Resized"].shape[:2]) == 320
