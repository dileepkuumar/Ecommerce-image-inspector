import numpy as np
import pytest

from modules.background_analysis import analyze_background, analyze_positioning
from modules.dataset_builder import background, positioning
from modules.segmentation import dice, draw_segmentation_overlay, iou, segment_product


def gt(alpha):
    return (alpha > 0.5).astype(np.uint8) * 255


@pytest.mark.parametrize("method,min_iou", [("border", 0.85), ("otsu", 0.6), ("grabcut", 0.8)])
def test_segmentation_matches_ground_truth(product, method, min_iou):
    rgb, alpha = product
    seg = segment_product(rgb, method)
    assert seg.success
    assert iou(seg.mask, gt(alpha)) > min_iou
    assert seg.bbox is not None and seg.n_components >= 1
    assert {"Opened", "Closed", "Final mask"} <= set(seg.stages)
    if method != "grabcut":
        assert "Threshold" in seg.stages


def test_unknown_method():
    with pytest.raises(ValueError):
        segment_product(np.zeros((10, 10, 3), np.uint8), "magic")


def test_blank_image_does_not_crash():
    seg = segment_product(np.full((200, 200, 3), 255, np.uint8))
    assert not seg.success and seg.bbox is None
    pos = analyze_positioning(seg, (200, 200))
    assert pos["seg_success"] == 0.0


def test_border_model_handles_light_product_on_dark_background():
    """Grey-level Otsu assumes a product darker than its background; the border colour model does not."""
    img = np.full((300, 300, 3), 60, np.uint8)
    truth = np.zeros((300, 300), np.uint8)
    truth[90:210, 100:200] = 255
    img[truth > 0] = (230, 220, 200)
    assert iou(segment_product(img, "border").mask, truth) > 0.95
    assert iou(segment_product(img, "otsu").mask, truth) < 0.5


def test_background_metrics_white_vs_coloured(product):
    rgb, alpha = product
    white = analyze_background(rgb, segment_product(rgb))
    rng = np.random.default_rng(1)
    while True:   # pick a solid colour background variant
        img, a, p = background(rgb, alpha, rng)
        if p["type"] == "solid_colour":
            break
    coloured = analyze_background(img, segment_product(img))
    assert white["bg_white_ratio"] > 0.9
    assert coloured["bg_white_ratio"] < 0.3


def test_positioning_detects_cropped_product(product):
    rgb, alpha = product
    rng = np.random.default_rng(0)
    while True:
        img, a, p = positioning(rgb, alpha, rng)
        if p["type"] == "off_centre_cropped":
            break
    pos = analyze_positioning(segment_product(img), img.shape)
    assert pos["sides_touching"] >= 1
    centred = analyze_positioning(segment_product(rgb), rgb.shape)
    assert centred["sides_touching"] == 0 and centred["center_offset"] < 0.1


def test_iou_and_dice():
    a = np.zeros((10, 10), np.uint8); a[:5] = 255
    b = np.zeros((10, 10), np.uint8); b[:, :5] = 255
    assert iou(a, b) == pytest.approx(25 / 75)
    assert dice(a, b) == pytest.approx(0.5)
    assert iou(np.zeros((3, 3)), np.zeros((3, 3))) == 1.0


def test_overlay_shape(product):
    rgb, _ = product
    out = draw_segmentation_overlay(rgb, segment_product(rgb))
    assert out.shape == rgb.shape and out.dtype == np.uint8
