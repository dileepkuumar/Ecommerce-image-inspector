import cv2
import numpy as np
import pytest

from modules.feature_extraction import FEATURE_NAMES, analyze_image
from modules.quality_metrics import (compute_quality_metrics, estimate_noise_immerkaer, estimate_noise_wavelet,
                                     impulse_noise_ratio, resolution_info)


def test_immerkaer_and_wavelet_estimate_known_noise(rng):
    flat = np.full((300, 300), 128.0)
    for sigma in (5.0, 15.0):
        noisy = np.clip(flat + rng.normal(0, sigma, flat.shape), 0, 255).astype(np.uint8)
        assert estimate_noise_immerkaer(noisy, exclude_edges=False) == pytest.approx(sigma, rel=0.15)
        assert estimate_noise_wavelet(noisy) == pytest.approx(sigma, rel=0.15)


def test_noise_estimate_ignores_clean_edges(product):
    gray = cv2.cvtColor(product[0], cv2.COLOR_RGB2GRAY)
    assert estimate_noise_immerkaer(gray) < 1.5


def test_impulse_ratio(rng):
    img = np.full((200, 200), 128, np.uint8)
    assert impulse_noise_ratio(img) == 0
    u = rng.random(img.shape)
    img[u < 0.02] = 0
    assert impulse_noise_ratio(img) == pytest.approx(0.02, abs=0.006)


def test_blur_lowers_normalised_sharpness(product):
    rgb, _ = product
    sharp = compute_quality_metrics(rgb, rgb.shape[:2])
    blurred = compute_quality_metrics(cv2.GaussianBlur(rgb, (0, 0), 4), rgb.shape[:2])
    assert blurred["sharpness_normalized"] < 0.5 * sharp["sharpness_normalized"]
    assert blurred["sharpness_tile"] < sharp["sharpness_tile"]


def test_normalised_sharpness_is_gain_invariant(product):
    rgb, _ = product
    dark = (rgb.astype(np.float32) * 0.4).astype(np.uint8)
    a = compute_quality_metrics(rgb, rgb.shape[:2])
    b = compute_quality_metrics(dark, rgb.shape[:2])
    assert b["sharpness_tile"] < 0.3 * a["sharpness_tile"]                  # raw measure collapses
    assert b["sharpness_normalized"] == pytest.approx(a["sharpness_normalized"], rel=0.25)  # normalised does not


def test_brightness_with_mask(product):
    rgb, alpha = product
    mask = (alpha > 0.5).astype(np.uint8) * 255
    m = compute_quality_metrics(rgb, rgb.shape[:2], mask)
    assert m["brightness_mean"] > m["fg_brightness_mean"]   # white background is brighter than the product
    assert 0 <= m["fg_dark_clip_fraction"] <= 1


def test_resolution_info():
    info = resolution_info(400, 800)
    assert info["min_side"] == 400 and info["aspect_ratio"] == 2.0 and info["meets_min_resolution"] == 0.0


def test_analyze_image_returns_full_feature_vector(product):
    res = analyze_image(product[0])
    assert list(res.features) == FEATURE_NAMES
    assert np.all(np.isfinite(res.feature_vector()))
    assert res.timings_ms["total"] > 0


def test_analyze_image_handles_grayscale_and_odd_sizes():
    gray = np.full((90, 333), 255, np.uint8)
    gray[30:60, 100:200] = 40
    res = analyze_image(gray)
    assert res.features["width"] == 333 and res.features["height"] == 90
