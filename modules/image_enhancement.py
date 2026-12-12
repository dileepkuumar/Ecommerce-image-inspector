"""Optional enhancement: lighting correction, denoising, contrast enhancement, sharpening.

Enhancement can improve the *visual* quality of mildly defective images, but it
cannot reconstruct detail that was never captured (heavy blur, very low
resolution, clipped highlights). PSNR/SSIM against the ORIGINAL upload only
measure how much the image changed; they measure restoration quality only
when a clean reference exists (as in the synthetic evaluation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from modules.preprocessing import apply_clahe, unsharp_mask


@dataclass
class EnhancementResult:
    stages: dict[str, np.ndarray]
    steps_applied: list[str] = field(default_factory=list)

    @property
    def final(self) -> np.ndarray:
        return self.stages["Final enhanced"]


def gamma_correction(rgb: np.ndarray, gamma: float) -> np.ndarray:
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(rgb, lut)


def auto_exposure(rgb: np.ndarray, mask: np.ndarray | None = None, target: float = 0.5) -> tuple[np.ndarray, float]:
    """Choose gamma so the product (or whole image) mean moves toward ``target``."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    region = gray[mask > 0] if mask is not None and np.count_nonzero(mask) > 100 else gray.ravel()
    mean = float(np.clip(region.mean(), 0.02, 0.98))
    gamma = float(np.clip(np.log(target) / np.log(mean), 0.35, 2.5))
    return gamma_correction(rgb, gamma), gamma


def denoise(rgb: np.ndarray, noise_sigma: float, impulse_ratio: float) -> tuple[np.ndarray, str]:
    if impulse_ratio > 0.002:
        return cv2.medianBlur(rgb, 3 if impulse_ratio < 0.02 else 5), "median filter (impulse noise)"
    h = float(np.clip(noise_sigma * 1.2, 3.0, 25.0))
    out = cv2.fastNlMeansDenoisingColored(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None, h, h, 7, 21)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), f"non-local means (h={h:.1f})"


def enhance_image(rgb: np.ndarray, features: dict[str, float] | None = None,
                  mask: np.ndarray | None = None, adaptive: bool = True) -> EnhancementResult:
    """Run every enhancement stage; the final image chains only the useful steps.

    adaptive=True uses the measured defects to decide which steps go into the
    final image (e.g. no sharpening of a noisy image, no gamma on a
    well-exposed one). adaptive=False chains all steps.
    """
    f = features or {}
    noise_sigma = f.get("noise_sigma", 0.0)
    impulse = f.get("impulse_noise_ratio", 0.0)
    noisy = noise_sigma > 2.5 or impulse > 0.002

    denoised, how = denoise(rgb, max(noise_sigma, 3.0), impulse)
    contrast = apply_clahe(rgb, clip_limit=2.0)
    sharpened = unsharp_mask(rgb, sigma=1.5, amount=1.0)
    exposure, gamma = auto_exposure(rgb, mask)

    steps: list[str] = []
    final = rgb.copy()
    if not adaptive or noisy:
        final, how2 = denoise(final, max(noise_sigma, 3.0), impulse)
        steps.append(f"Denoise: {how2}")
    bad_exposure = (f.get("brightness_mean", 255) < 150 and f.get("fg_brightness_mean", 255) < 45) \
        or f.get("fg_brightness_mean", 0) > 220
    if not adaptive or bad_exposure:
        final, g = auto_exposure(final, mask)
        steps.append(f"Exposure: gamma {g:.2f}")
    low_contrast = f.get("dynamic_range", 255) < 80 or f.get("contrast_std", 100) < 18
    if not adaptive or low_contrast or bad_exposure:
        final = apply_clahe(final, clip_limit=2.0)
        steps.append("Contrast: CLAHE on L channel")
    if not adaptive or (not noisy and f.get("sharpness_normalized", 1.0) < 1.2):
        final = unsharp_mask(final, sigma=1.5, amount=0.8 if adaptive else 1.0)
        steps.append("Sharpen: unsharp mask")
    if not steps:
        steps.append("No enhancement needed by the measured metrics.")
    return EnhancementResult({
        "Original": rgb,
        f"Exposure corrected (gamma {gamma:.2f})": exposure,
        "Contrast enhanced (CLAHE)": contrast,
        f"Denoised ({how})": denoised,
        "Sharpened (unsharp mask)": sharpened,
        "Final enhanced": final,
    }, steps)


def compare_images(reference: np.ndarray, test: np.ndarray) -> dict[str, float] | None:
    """PSNR (dB) and SSIM; returns None when the dimensions differ."""
    if reference.shape != test.shape:
        return None
    mse = float(np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2))
    psnr = float("inf") if mse == 0 else peak_signal_noise_ratio(reference, test, data_range=255)
    ssim = structural_similarity(reference, test, channel_axis=2, data_range=255)
    return {"psnr_db": float(psnr), "ssim": float(ssim)}
