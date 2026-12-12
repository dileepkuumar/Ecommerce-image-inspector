"""Image acquisition: loading, format validation and integrity checks.

Internally every image is an RGB ``uint8`` NumPy array of shape (H, W, 3).
Grayscale, palette and RGBA inputs are converted (transparent pixels are
composited onto white, which is how a marketplace would display them).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import DEFAULT_CONFIG, SUPPORTED_EXTENSIONS, InspectionConfig

SUPPORTED_PIL_FORMATS = {"JPEG", "PNG", "WEBP", "MPO"}  # MPO = multi-picture JPEG from phones
MAX_FILE_BYTES = 40 * 1024 * 1024
MAX_PIXELS = 60_000_000


class ImageLoadError(ValueError):
    """Raised when a file cannot be used as an input image."""


@dataclass
class LoadedImage:
    rgb: np.ndarray
    filename: str
    file_format: str
    original_mode: str
    file_size_bytes: int
    warnings: list[str] = field(default_factory=list)

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])


def _check_extension(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in SUPPORTED_EXTENSIONS:
        raise ImageLoadError(
            f"Unsupported file extension '{suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )


def _to_rgb(img: Image.Image, warnings: list[str]) -> Image.Image:
    """Convert any PIL mode to RGB; composite transparency on white."""
    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    if has_alpha:
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        warnings.append("Image had transparency; transparent pixels were composited on white.")
        return Image.alpha_composite(white, rgba).convert("RGB")
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float64)
        span = max(arr.max() - arr.min(), 1.0)
        arr = ((arr - arr.min()) / span * 255.0).astype(np.uint8)
        warnings.append("16-bit image was rescaled to 8-bit.")
        return Image.fromarray(arr).convert("RGB")
    if img.mode != "RGB":
        if img.mode in ("L", "1"):
            warnings.append("Grayscale input converted to 3-channel RGB.")
        return img.convert("RGB")
    return img


def load_image_bytes(data: bytes, filename: str = "upload") -> LoadedImage:
    """Decode raw bytes into a validated RGB array."""
    if data is None or len(data) == 0:
        raise ImageLoadError("The uploaded file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ImageLoadError(f"File is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    _check_extension(filename)

    # Pass 1: structural verification (detects many truncated/corrupted files)
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageLoadError(f"'{filename}' is corrupted or not a supported image ({exc}).") from exc

    # Pass 2: full decode (verify() leaves the object unusable)
    warnings: list[str] = []
    try:
        with Image.open(io.BytesIO(data)) as img:
            file_format = (img.format or "").upper()
            if file_format not in SUPPORTED_PIL_FORMATS:
                raise ImageLoadError(
                    f"Image format '{file_format or 'unknown'}' is not supported (JPG, PNG, WEBP only)."
                )
            if img.width * img.height > MAX_PIXELS:
                raise ImageLoadError("Image has too many pixels to analyse safely (> 60 MP).")
            original_mode = img.mode
            img.load()
            img = ImageOps.exif_transpose(img)
            rgb_img = _to_rgb(img, warnings)
            rgb = np.ascontiguousarray(np.asarray(rgb_img, dtype=np.uint8))
    except Image.DecompressionBombError as exc:
        raise ImageLoadError(f"Image rejected as a decompression bomb: {exc}") from exc
    except OSError as exc:  # truncated data that passed verify()
        raise ImageLoadError(f"'{filename}' could not be fully decoded ({exc}).") from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ImageLoadError(f"Decoded image has unexpected shape {rgb.shape}.")
    return LoadedImage(rgb=rgb, filename=filename, file_format=file_format,
                       original_mode=original_mode, file_size_bytes=len(data), warnings=warnings)


def load_image_path(path: str | Path) -> LoadedImage:
    path = Path(path)
    if not path.exists():
        raise ImageLoadError(f"File not found: {path}")
    if not path.is_file():
        raise ImageLoadError(f"Not a file: {path}")
    return load_image_bytes(path.read_bytes(), filename=path.name)


def ensure_rgb_array(img: np.ndarray) -> np.ndarray:
    """Accept grayscale (H,W), (H,W,1), RGB or RGBA arrays and return RGB uint8."""
    if not isinstance(img, np.ndarray):
        raise ImageLoadError("Expected a NumPy array image.")
    if img.size == 0:
        raise ImageLoadError("Image array is empty.")
    arr = img
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[..., 3:4].astype(np.float32) / 255.0
        arr = (arr[..., :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    elif not (arr.ndim == 3 and arr.shape[2] == 3):
        raise ImageLoadError(f"Unsupported array shape {img.shape}.")
    return np.ascontiguousarray(arr)


def check_integrity(rgb: np.ndarray, cfg: InspectionConfig = DEFAULT_CONFIG) -> list[dict]:
    """Return integrity problems (tiny image, odd aspect ratio, blank image)."""
    problems: list[dict] = []
    h, w = rgb.shape[:2]
    if min(h, w) < cfg.hard_min_side:
        problems.append({"code": "invalid_size", "severity": "critical",
                         "message": f"Image is only {w}x{h} px; too small to analyse."})
    aspect = max(w, h) / max(min(w, h), 1)
    if aspect > cfg.max_aspect_ratio:
        problems.append({"code": "aspect_ratio", "severity": "major",
                         "message": f"Unusual aspect ratio {aspect:.2f}:1 (limit {cfg.max_aspect_ratio}:1)."})
    if float(rgb.std()) < 1.0:
        problems.append({"code": "blank_image", "severity": "critical",
                         "message": "Image is a single flat colour (blank or failed capture)."})
    return problems
