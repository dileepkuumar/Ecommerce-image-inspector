"""Classical DIP preprocessing operations (OpenCV + NumPy).

All functions take and return RGB ``uint8`` arrays unless stated otherwise.
"""
from __future__ import annotations

import cv2
import numpy as np


def _odd(value: float, minimum: int = 3) -> int:
    k = max(int(round(value)), minimum)
    return k if k % 2 == 1 else k + 1


def resize_keep_aspect(img: np.ndarray, max_side: int, upscale: bool = False) -> tuple[np.ndarray, float]:
    """Resize so the longer side equals ``max_side``; returns (image, scale).

    INTER_AREA is used for shrinking (anti-aliased), INTER_CUBIC for enlarging.
    By default images are never upscaled, because upscaling would hide a
    low-resolution problem and change the sharpness measurements.
    """
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest == max_side or (longest < max_side and not upscale):
        return img.copy(), 1.0
    scale = max_side / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, new_size, interpolation=interp), scale


def to_gray(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 2:
        return rgb.copy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def to_hsv(rgb: np.ndarray) -> np.ndarray:
    """OpenCV 8-bit HSV: H in [0,179], S and V in [0,255]."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


def hsv_channels_for_display(hsv: np.ndarray) -> dict[str, np.ndarray]:
    h, s, v = cv2.split(hsv)
    hue_vis = cv2.cvtColor(cv2.merge([h, np.full_like(s, 255), np.full_like(v, 255)]), cv2.COLOR_HSV2RGB)
    return {"Hue": hue_vis, "Saturation": s, "Value": v}


def normalize_intensity(img: np.ndarray) -> np.ndarray:
    """Min-max contrast stretch to the full 0-255 range (per channel)."""
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def histogram_equalization(rgb: np.ndarray) -> np.ndarray:
    """Global histogram equalisation on the luma (Y) channel only, so colours are kept."""
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def apply_clahe(rgb: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation on the L channel of CIELAB."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gaussian_denoise(img: np.ndarray, ksize: int = 5, sigma: float = 0.0) -> np.ndarray:
    k = _odd(ksize)
    return cv2.GaussianBlur(img, (k, k), sigma)


def median_denoise(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Median filter: the classical choice for impulse (salt-and-pepper) noise."""
    return cv2.medianBlur(img, _odd(ksize))


def sharpen(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Laplacian sharpening: I + strength * (-Laplacian(I)) with a 4-neighbour kernel."""
    kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32) * strength
    kernel[1, 1] += 1.0
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT)


def unsharp_mask(img: np.ndarray, sigma: float = 1.5, amount: float = 1.0) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blurred, -amount, 0)


def preprocess_pipeline(rgb: np.ndarray, max_side: int = 640) -> dict[str, np.ndarray]:
    """Run every preprocessing stage and return the intermediate images (for display)."""
    resized, _ = resize_keep_aspect(rgb, max_side)
    gray = to_gray(resized)
    hsv = to_hsv(resized)
    return {
        "Resized": resized,
        "Grayscale": gray,
        "HSV (as RGB view)": hsv,
        "Normalized": normalize_intensity(resized),
        "Histogram equalized": histogram_equalization(resized),
        "CLAHE": apply_clahe(resized),
        "Gaussian blur": gaussian_denoise(resized, 5),
        "Median filter": median_denoise(resized, 5),
        "Sharpened": sharpen(resized, 0.8),
    }
