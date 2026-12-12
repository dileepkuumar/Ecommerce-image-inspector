"""No-reference image-quality measurements.

Sharpness, brightness, contrast, noise and resolution are measured with
classical DIP operators. Measurements that depend on the product region take
an optional binary foreground mask (from ``segmentation.py``).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from config import DEFAULT_CONFIG, InspectionConfig


# ---------------------------------------------------------------- sharpness
def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the 3x3 Laplacian response (classic focus measure)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F, ksize=3).var())


def tile_sharpness(gray: np.ndarray, grid: int = 8, top_fraction: float = 0.25) -> float:
    """Mean Laplacian variance of the sharpest tiles.

    Product photos are mostly flat white background, which drags a global
    Laplacian variance down even when the product is perfectly sharp. Using the
    top 25% of an 8x8 tile grid measures the detailed (product) part instead.
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    h, w = gray.shape
    ys = np.linspace(0, h, grid + 1, dtype=int)
    xs = np.linspace(0, w, grid + 1, dtype=int)
    values = []
    for i in range(grid):
        for j in range(grid):
            tile = lap[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if tile.size:
                values.append(tile.var())
    values = np.sort(np.asarray(values))[::-1]
    k = max(1, int(len(values) * top_fraction))
    return float(values[:k].mean())


def tenengrad(gray: np.ndarray) -> float:
    """Mean squared Sobel gradient magnitude (Tenengrad focus measure)."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def edge_density(gray: np.ndarray, low: int = 50, high: int = 150) -> float:
    edges = cv2.Canny(gray, low, high)
    return float(np.count_nonzero(edges)) / edges.size


# ------------------------------------------------------- brightness/contrast
def brightness_contrast(gray: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    g = gray.astype(np.float64)
    out = {
        "brightness_mean": float(g.mean()),
        "contrast_std": float(g.std()),
        "dynamic_range": float(np.percentile(g, 99) - np.percentile(g, 1)),
    }
    if mask is not None and np.count_nonzero(mask) > 50:
        fg = g[mask > 0]
    else:
        fg = g.ravel()
    out.update({
        "fg_brightness_mean": float(fg.mean()),
        "fg_contrast_std": float(fg.std()),
        "fg_dark_clip_fraction": float(np.mean(fg <= 10)),
        "fg_bright_clip_fraction": float(np.mean(fg >= 250)),
    })
    return out


# --------------------------------------------------------------------- noise
_IMMERKAER_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


def estimate_noise_immerkaer(gray: np.ndarray, exclude_edges: bool = True) -> float:
    """Immerkaer (1996) fast noise sigma estimate.

    The kernel is the difference of two Laplacians, so it cancels smooth image
    structure and responds mostly to noise. Strong edges still leak through, so
    by default the 15% of pixels with the highest (pre-smoothed) gradient are
    excluded and the estimate is computed on flat regions only.
    """
    g = gray.astype(np.float64)
    resp = np.abs(cv2.filter2D(g, -1, _IMMERKAER_KERNEL, borderType=cv2.BORDER_REFLECT))
    resp = resp[1:-1, 1:-1]
    if exclude_edges:
        smooth = cv2.GaussianBlur(g, (5, 5), 1.5)
        gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)[1:-1, 1:-1]
        flat = mag <= np.percentile(mag, 85)
        if np.count_nonzero(flat) > 100:
            resp = resp[flat]
    return float(math.sqrt(math.pi / 2.0) * resp.mean() / 6.0)


def estimate_noise_wavelet(gray: np.ndarray) -> float:
    """Donoho-Johnstone wavelet noise estimate: sigma = median(|HH|) / 0.6745.

    HH is the finest diagonal detail band of a one-level orthonormal Haar
    transform, computed directly with NumPy (no PyWavelets dependency).
    """
    g = gray.astype(np.float64)
    h, w = (g.shape[0] // 2) * 2, (g.shape[1] // 2) * 2
    if h < 2 or w < 2:
        return 0.0
    g = g[:h, :w]
    a, b = g[0::2, 0::2], g[0::2, 1::2]
    c, d = g[1::2, 0::2], g[1::2, 1::2]
    hh = (a - b - c + d) / 2.0
    return float(np.median(np.abs(hh)) / 0.6745)


def impulse_noise_ratio(gray: np.ndarray) -> float:
    """Share of pixels that look like salt-and-pepper impulses.

    A pixel counts if it is near-black/near-white AND differs from its 3x3
    median by more than 80 grey levels.
    """
    med = cv2.medianBlur(gray, 3)
    diff = np.abs(gray.astype(np.int16) - med.astype(np.int16))
    extreme = (gray <= 15) | (gray >= 240)
    return float(np.mean(extreme & (diff > 80)))


# ---------------------------------------------------------------- resolution
def resolution_info(height: int, width: int, cfg: InspectionConfig = DEFAULT_CONFIG) -> dict[str, float]:
    return {
        "width": float(width),
        "height": float(height),
        "min_side": float(min(width, height)),
        "megapixels": float(width * height) / 1e6,
        "aspect_ratio": float(max(width, height)) / max(min(width, height), 1),
        "meets_min_resolution": float(width >= cfg.min_width and height >= cfg.min_height),
    }


def compute_quality_metrics(analysis_rgb: np.ndarray, original_hw: tuple[int, int],
                            mask: np.ndarray | None = None,
                            cfg: InspectionConfig = DEFAULT_CONFIG) -> dict[str, float]:
    """All no-reference quality measurements for one image.

    ``analysis_rgb`` is the (possibly downscaled) analysis copy; resolution
    is reported for the ORIGINAL size given by ``original_hw``.
    """
    gray = cv2.cvtColor(analysis_rgb, cv2.COLOR_RGB2GRAY)
    metrics: dict[str, float] = {}
    metrics.update(resolution_info(original_hw[0], original_hw[1], cfg))
    metrics["sharpness_laplacian_global"] = laplacian_variance(gray)
    metrics["sharpness_tile"] = tile_sharpness(gray)
    metrics["sharpness_tenengrad"] = tenengrad(gray)
    metrics["edge_density"] = edge_density(gray)
    metrics.update(brightness_contrast(gray, mask))
    # Contrast-normalised focus measure: Laplacian variance scales with the
    # square of image gain, so dividing by grey variance makes dark or
    # low-contrast (but in-focus) images stop looking "blurry".
    metrics["sharpness_normalized"] = metrics["sharpness_tile"] / (metrics["contrast_std"] ** 2 + 1.0)
    metrics["noise_sigma"] = estimate_noise_immerkaer(gray)
    metrics["noise_sigma_wavelet"] = estimate_noise_wavelet(gray)
    metrics["impulse_noise_ratio"] = impulse_noise_ratio(gray)
    return metrics
