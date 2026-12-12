"""Quality classification: rule-based baseline and ML (scikit-learn) classifier."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from config import DEFAULT_CONFIG, LABELS, InspectionConfig
from modules.feature_extraction import FEATURE_NAMES, features_to_frame
from modules.scoring import detect_defects, rule_label


class ModelNotAvailableError(FileNotFoundError):
    """Raised when a trained model file is missing or incompatible."""


class RuleBasedClassifier:
    """Baseline: fixed, human-readable thresholds from ``config.py``."""

    name = "Rule-based baseline"

    def __init__(self, cfg: InspectionConfig = DEFAULT_CONFIG):
        self.cfg = cfg

    def predict_one(self, features: dict[str, float]) -> tuple[str, list[str]]:
        defects = detect_defects(features, self.cfg)
        return rule_label(defects), [d.message for d in defects if d.severity != "minor"]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict_one(row)[0] for row in frame[FEATURE_NAMES].to_dict("records")])


class MLQualityClassifier:
    """Wrapper around a fitted scikit-learn estimator saved with joblib."""

    def __init__(self, estimator, feature_names: list[str], labels: list[str], metadata: dict | None = None):
        self.estimator = estimator
        self.feature_names = list(feature_names)
        self.labels = list(labels)
        self.metadata = metadata or {}

    @property
    def name(self) -> str:
        return self.metadata.get("display_name", type(self.estimator).__name__)

    # -------------------------------------------------------------- io
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"estimator": self.estimator, "feature_names": self.feature_names,
                     "labels": self.labels, "metadata": self.metadata,
                     "sklearn_version": sklearn.__version__}, path)

    @classmethod
    def load(cls, path: Path) -> "MLQualityClassifier":
        path = Path(path)
        if not path.exists():
            raise ModelNotAvailableError(
                f"Model file not found: {path.name}. Train it with:  python models/train_model.py")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                bundle = joblib.load(path)
            except (AttributeError, ModuleNotFoundError, ImportError, ValueError, EOFError, TypeError) as exc:
                raise ModelNotAvailableError(
                    f"{path.name} could not be loaded with this scikit-learn/NumPy version ({exc}). "
                    "Retrain it with:  python models/train_model.py") from exc
        version_notes = [str(w.message) for w in caught if "version" in str(w.message).lower()]
        if not isinstance(bundle, dict) or "estimator" not in bundle:
            raise ModelNotAvailableError(f"{path.name} is not a model bundle created by train_model.py.")
        if bundle["feature_names"] != FEATURE_NAMES:
            raise ModelNotAvailableError(
                f"{path.name} was trained on a different feature set. Re-run: python models/train_model.py")
        meta = dict(bundle.get("metadata", {}))
        meta["trained_with_sklearn"] = bundle.get("sklearn_version")
        if version_notes or bundle.get("sklearn_version") != sklearn.__version__:
            meta["version_warning"] = (f"Model trained with scikit-learn {bundle.get('sklearn_version')}, running "
                                       f"{sklearn.__version__}. Retrain (python models/train_model.py) if results look wrong.")
        return cls(bundle["estimator"], bundle["feature_names"], bundle["labels"], meta)

    # -------------------------------------------------------- inference
    def _frame(self, features) -> pd.DataFrame:
        if isinstance(features, pd.DataFrame):
            return features[self.feature_names]
        return features_to_frame(features)[self.feature_names]

    def predict(self, features) -> np.ndarray:
        return self.estimator.predict(self._frame(features))

    def predict_proba(self, features) -> pd.DataFrame:
        proba = self.estimator.predict_proba(self._frame(features))
        return pd.DataFrame(proba, columns=list(self.estimator.classes_))

    def predict_one(self, features: dict[str, float]) -> tuple[str, dict[str, float]]:
        proba = self.predict_proba(features).iloc[0]
        return str(proba.idxmax()), {k: float(v) for k, v in proba.sort_values(ascending=False).items()}

    def feature_importances(self) -> pd.Series | None:
        imp = getattr(self.estimator, "feature_importances_", None)
        if imp is None:
            return None
        return pd.Series(imp, index=self.feature_names).sort_values(ascending=False)


def load_metadata(path: Path) -> dict:
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


__all__ = ["RuleBasedClassifier", "MLQualityClassifier", "ModelNotAvailableError", "LABELS", "load_metadata"]
