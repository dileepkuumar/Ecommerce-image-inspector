import io

import numpy as np
import pytest
from PIL import Image

from conftest import encode
from modules.image_loader import (ImageLoadError, check_integrity, ensure_rgb_array, load_image_bytes,
                                  load_image_path)


@pytest.mark.parametrize("fmt,name", [("PNG", "a.png"), ("JPEG", "a.jpg"), ("JPEG", "a.jpeg"), ("WEBP", "a.webp")])
def test_supported_formats_load_as_rgb(product, fmt, name):
    rgb, _ = product
    loaded = load_image_bytes(encode(rgb, fmt), name)
    assert loaded.rgb.shape == rgb.shape
    assert loaded.rgb.dtype == np.uint8
    assert loaded.file_format in {"PNG", "JPEG", "WEBP"}


def test_grayscale_input_becomes_three_channels(product):
    rgb, _ = product
    loaded = load_image_bytes(encode(rgb, "PNG", mode="L"), "gray.png")
    assert loaded.rgb.shape == rgb.shape
    assert loaded.original_mode == "L"
    assert np.array_equal(loaded.rgb[..., 0], loaded.rgb[..., 1])
    assert any("Grayscale" in w for w in loaded.warnings)


def test_rgba_transparency_composited_on_white():
    rgba = np.zeros((50, 60, 4), np.uint8)
    rgba[..., 0] = 200
    rgba[10:20, 10:20, 3] = 255           # only a small opaque square
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    loaded = load_image_bytes(buf.getvalue(), "alpha.png")
    assert tuple(loaded.rgb[0, 0]) == (255, 255, 255)
    assert tuple(loaded.rgb[15, 15]) == (200, 0, 0)


def test_empty_upload_rejected():
    with pytest.raises(ImageLoadError, match="empty"):
        load_image_bytes(b"", "x.png")


def test_corrupted_bytes_rejected():
    with pytest.raises(ImageLoadError, match="corrupted|not a supported"):
        load_image_bytes(b"this is not an image at all" * 20, "broken.jpg")


def test_truncated_jpeg_rejected(product):
    data = encode(product[0], "JPEG")
    with pytest.raises(ImageLoadError):
        load_image_bytes(data[: len(data) // 3], "truncated.jpg")


def test_unsupported_extension_rejected(product):
    with pytest.raises(ImageLoadError, match="extension"):
        load_image_bytes(encode(product[0], "PNG"), "image.gif")


def test_unsupported_format_with_allowed_extension_rejected(product):
    buf = io.BytesIO()
    Image.fromarray(product[0]).save(buf, format="GIF")
    with pytest.raises(ImageLoadError, match="format"):
        load_image_bytes(buf.getvalue(), "fake.png")


def test_missing_file(tmp_path):
    with pytest.raises(ImageLoadError, match="not found"):
        load_image_path(tmp_path / "nope.jpg")


def test_load_from_path(tmp_path, product):
    p = tmp_path / "p.png"
    p.write_bytes(encode(product[0]))
    assert load_image_path(p).rgb.shape == product[0].shape


@pytest.mark.parametrize("arr", [np.zeros((10, 12), np.uint8), np.zeros((10, 12, 1), np.uint8),
                                 np.zeros((10, 12, 4), np.uint8), np.zeros((10, 12, 3), np.float32)])
def test_ensure_rgb_array(arr):
    out = ensure_rgb_array(arr)
    assert out.shape == (10, 12, 3) and out.dtype == np.uint8


def test_ensure_rgb_array_rejects_empty():
    with pytest.raises(ImageLoadError):
        ensure_rgb_array(np.zeros((0, 0, 3), np.uint8))


def test_integrity_checks():
    tiny = np.random.default_rng(0).integers(0, 255, (20, 20, 3), dtype=np.uint8)
    assert any(p["code"] == "invalid_size" for p in check_integrity(tiny))
    wide = np.random.default_rng(0).integers(0, 255, (100, 500, 3), dtype=np.uint8)
    assert any(p["code"] == "aspect_ratio" for p in check_integrity(wide))
    blank = np.full((100, 100, 3), 255, np.uint8)
    assert any(p["code"] == "blank_image" for p in check_integrity(blank))
