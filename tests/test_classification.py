import json

import cv2
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from config import DEFAULT_CONFIG, GOOD, LABELS, RF_MODEL_PATH
from modules.classification import MLQualityClassifier, ModelNotAvailableError, RuleBasedClassifier
from modules.dataset_builder import DEGRADATION_FOR_LABEL, DEGRADATIONS, render_product
from modules.evaluation import classification_metrics, group_split
from modules.feature_extraction import FEATURE_NAMES, analyze_image
from modules.image_enhancement import compare_images, enhance_image
from modules.report_generator import build_report_dict, render_html_report, save_report
from modules.scoring import build_quality_report, score_higher_better, score_lower_better


def features_of(img):
    return analyze_image(img).features


@pytest.fixture(scope="module")
def degraded_set():
    """One clean base + one degraded copy per class (several bases, for a tiny training set)."""
    rng = np.random.default_rng(11)
    rows = []
    for i in range(6):
        rgb, alpha, _ = render_product(rng, (560, 560), ["box", "bottle", "can", "bag", "mug", "tshirt"][i])
        for label in LABELS:
            img, _, _ = DEGRADATIONS[DEGRADATION_FOR_LABEL[label]](rgb, alpha, rng)
            rows.append({"base_id": f"b{i}", "label": label, **features_of(img)})
    return pd.DataFrame(rows)


def test_rule_classifier_on_clear_cases(product):
    rgb, _ = product
    rule = RuleBasedClassifier()
    assert rule.predict_one(features_of(rgb))[0] == GOOD
    assert rule.predict_one(features_of(cv2.GaussianBlur(rgb, (0, 0), 5)))[0] == "Poor Sharpness"
    assert rule.predict_one(features_of(cv2.resize(rgb, (250, 250), interpolation=cv2.INTER_AREA)))[0] == "Low Resolution"
    noisy = np.clip(rgb + np.random.default_rng(0).normal(0, 25, rgb.shape), 0, 255).astype(np.uint8)
    assert rule.predict_one(features_of(noisy))[0] == "Excessive Noise"
    dark = (((rgb / 255.0) ** 1.8) * 0.3 * 255).astype(np.uint8)
    assert rule.predict_one(features_of(dark))[0] == "Poor Lighting"


def test_quality_report_pass_and_fail(product):
    rgb, _ = product
    good = build_quality_report(features_of(rgb))
    assert good.status == "PASS" and good.overall_score >= DEFAULT_CONFIG.pass_score and not good.reasons
    bad = build_quality_report(features_of(cv2.GaussianBlur(rgb, (0, 0), 6)))
    assert bad.status == "FAIL" and bad.reasons and bad.recommendations
    assert bad.overall_score < good.overall_score
    assert 0 <= bad.overall_score <= 100


def test_score_curves():
    assert score_higher_better(10, 5, 10) == 100 and score_higher_better(5, 5, 10) == 50
    assert score_higher_better(0, 5, 10) == 0
    assert score_lower_better(0, 4, 10) == 100 and score_lower_better(4, 4, 10) == 50
    assert score_lower_better(10, 4, 10) == 0


def test_configurable_thresholds_change_outcome(product):
    small = cv2.resize(product[0], (400, 400), interpolation=cv2.INTER_AREA)
    f = features_of(small)
    assert build_quality_report(f).rule_label == "Low Resolution"
    relaxed = DEFAULT_CONFIG.updated(min_width=300, min_height=300)
    assert build_quality_report(f, relaxed).rule_label != "Low Resolution"


def test_group_split_has_no_leakage(degraded_set):
    split = group_split(degraded_set, "base_id", fractions=(0.5, 0.25, 0.25), seed=1)
    groups = {s: set(degraded_set.base_id[split == s]) for s in ("train", "val", "test")}
    assert not groups["train"] & groups["test"] and not groups["train"] & groups["val"]


def test_ml_model_save_load_roundtrip(tmp_path, degraded_set):
    est = RandomForestClassifier(n_estimators=30, random_state=0).fit(degraded_set[FEATURE_NAMES], degraded_set.label)
    model = MLQualityClassifier(est, FEATURE_NAMES, LABELS, {"display_name": "RF test"})
    path = tmp_path / "m.joblib"
    model.save(path)
    loaded = MLQualityClassifier.load(path)
    label, proba = loaded.predict_one(degraded_set.iloc[0][FEATURE_NAMES].to_dict())
    assert label in LABELS and abs(sum(proba.values()) - 1) < 1e-6
    assert loaded.feature_importances() is not None


def test_missing_model_file_raises_helpful_error(tmp_path):
    with pytest.raises(ModelNotAvailableError, match="train_model.py"):
        MLQualityClassifier.load(tmp_path / "missing.joblib")


def test_feature_mismatch_rejected(tmp_path, degraded_set):
    import joblib
    est = RandomForestClassifier(n_estimators=5).fit(degraded_set[FEATURE_NAMES[:3]], degraded_set.label)
    joblib.dump({"estimator": est, "feature_names": FEATURE_NAMES[:3], "labels": LABELS}, tmp_path / "old.joblib")
    with pytest.raises(ModelNotAvailableError, match="different feature set"):
        MLQualityClassifier.load(tmp_path / "old.joblib")


@pytest.mark.skipif(not RF_MODEL_PATH.exists(), reason="trained model not present (run models/train_model.py)")
def test_shipped_model_predicts_valid_label(product):
    model = MLQualityClassifier.load(RF_MODEL_PATH)
    label, _ = model.predict_one(features_of(product[0]))
    assert label in LABELS


def test_metrics_helper():
    m = classification_metrics(["a", "b", "a"], ["a", "a", "a"], ["a", "b"])
    assert m["accuracy"] == pytest.approx(2 / 3) and len(m["confusion_matrix"]) == 2


def test_enhancement_improves_noisy_image(product):
    rgb, _ = product
    noisy = np.clip(rgb + np.random.default_rng(2).normal(0, 20, rgb.shape), 0, 255).astype(np.uint8)
    res = enhance_image(noisy, features_of(noisy))
    assert compare_images(rgb, res.final)["psnr_db"] > compare_images(rgb, noisy)["psnr_db"]
    assert compare_images(rgb, rgb[:10]) is None
    assert compare_images(rgb, rgb)["psnr_db"] == float("inf")


def test_report_generation(tmp_path, product):
    rgb, _ = product
    res = analyze_image(rgb)
    q = build_quality_report(res.features)
    rep = build_report_dict("x<y>.png", {"width": 640}, res, q, DEFAULT_CONFIG)
    json.dumps(rep, default=str)
    html = render_html_report(rep, {"Original": rgb, "Mask": res.segmentation.mask})
    assert "x&lt;y&gt;.png" in html and q.status in html
    j, h = save_report(rep, html, tmp_path / "reports", "x<y>")
    assert j.exists() and h.exists()
