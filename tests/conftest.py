import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from modules.dataset_builder import render_product  # noqa: E402


@pytest.fixture(scope="session")
def product():
    """A rendered product photo (640x640) with its ground-truth alpha mask."""
    rng = np.random.default_rng(7)
    rgb, alpha, _ = render_product(rng, (640, 640), "box")
    return rgb, alpha


@pytest.fixture()
def rng():
    return np.random.default_rng(123)


def encode(rgb: np.ndarray, fmt: str = "PNG", mode: str | None = None) -> bytes:
    import io
    from PIL import Image
    img = Image.fromarray(rgb)
    if mode:
        img = img.convert(mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()
