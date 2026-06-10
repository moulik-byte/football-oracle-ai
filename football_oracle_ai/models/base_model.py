"""
Football Oracle AI — Model Base
Module 4: Machine Learning Layer

Provides the abstract base class all ML models inherit from.
Handles:
  - Train / eval split
  - Model serialisation (joblib .pkl)
  - Metric computation and DB persistence (model_performance table)
  - SHAP value computation and natural language explanation generation
  - Model versioning (semver string tied to training date)
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
logging.basicConfig(format=LOG_FORMAT, level=logging.INFO)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"football_oracle.models.{name}")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))


def model_path(subdir: str, filename: str) -> Path:
    p = MODELS_DIR / subdir
    p.mkdir(parents=True, exist_ok=True)
    return p / filename


# ---------------------------------------------------------------------------
# DB connection
# ---------------------------------------------------------------------------

def get_db_session():
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise EnvironmentError("DATABASE_URL not set")
    engine = create_engine(url, pool_pre_ping=True)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    s = Session()
    return s


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

@dataclass
class ModelMetrics:
    model_name:    str
    model_version: str
    roc_auc:       float | None = None
    brier_score:   float | None = None
    log_loss_val:  float | None = None
    accuracy:      float | None = None
    calibration_error: float | None = None
    vs_elo_baseline:   float | None = None
    n_samples:     int   = 0
    train_from:    date | None = None
    train_to:      date | None = None
    eval_from:     date | None = None
    eval_to:       date | None = None
    extra:         dict  = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model_name":        self.model_name,
            "model_version":     self.model_version,
            "roc_auc":           self.roc_auc,
            "brier_score":       self.brier_score,
            "log_loss":          self.log_loss_val,
            "accuracy":          self.accuracy,
            "calibration_error": self.calibration_error,
            "vs_elo_baseline":   self.vs_elo_baseline,
            "n_samples":         self.n_samples,
            **self.extra,
        }

    def log_summary(self, logger: logging.Logger) -> None:
        logger.info(
            "Metrics | model=%s version=%s | auc=%.4f brier=%.4f acc=%.4f n=%d",
            self.model_name, self.model_version,
            self.roc_auc or 0, self.brier_score or 0,
            self.accuracy or 0, self.n_samples,
        )
        if self.vs_elo_baseline is not None:
            logger.info("  vs Elo baseline: %+.4f", self.vs_elo_baseline)


# ---------------------------------------------------------------------------
# SHAP explanation helpers
# ---------------------------------------------------------------------------

def compute_shap_values(
    model: Any,
    X: np.ndarray,
    feature_names: list[str],
    max_samples: int = 500,
) -> np.ndarray:
    """
    Compute SHAP values for a given model and feature matrix.
    Subsamples to max_samples rows for speed.
    """
    idx = np.random.choice(len(X), min(len(X), max_samples), replace=False)
    X_sample = X[idx]

    try:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_sample)
        return shap_vals
    except Exception:
        # Fallback to KernelExplainer for non-tree models
        explainer = shap.KernelExplainer(
            model.predict_proba if hasattr(model, "predict_proba") else model.predict,
            shap.sample(X_sample, 50),
        )
        return explainer.shap_values(X_sample)


def shap_to_factors(
    shap_values: np.ndarray,
    feature_names: list[str],
    top_n: int = 5,
) -> tuple[list[dict], list[dict]]:
    """
    Convert SHAP values for a single prediction into ranked positive/negative factors.

    Returns:
        (positive_factors, negative_factors)
        Each factor: {feature, shap_value, direction}
    """
    if shap_values.ndim > 1:
        # For multiclass: use class 0 (home win) shap values
        sv = shap_values[0] if shap_values.ndim == 2 else shap_values[:, 0]
    else:
        sv = shap_values

    pairs = list(zip(feature_names, sv))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)

    positive = [
        {"feature": f, "shap_value": round(float(v), 4), "direction": "positive"}
        for f, v in pairs if v > 0
    ][:top_n]

    negative = [
        {"feature": f, "shap_value": round(float(v), 4), "direction": "negative"}
        for f, v in pairs if v < 0
    ][:top_n]

    return positive, negative


def generate_nl_explanation(
    home_team: str,
    away_team: str,
    home_prob: float,
    draw_prob: float,
    away_prob: float,
    positive_factors: list[dict],
    negative_factors: list[dict],
) -> str:
    """
    Generate a natural language match prediction explanation from SHAP factors.
    No LLM required — template-based, deterministic, always available.
    """
    # Determine favourite
    probs = {"home": home_prob, "draw": draw_prob, "away": away_prob}
    favourite = max(probs, key=probs.get)

    if favourite == "home":
        outlook = f"{home_team} are favoured ({home_prob:.0%} win probability)"
    elif favourite == "away":
        outlook = f"{away_team} are favoured ({away_prob:.0%} win probability)"
    else:
        outlook = f"This match is close to a coin flip — draw probability is {draw_prob:.0%}"

    # Format key factors
    factor_labels = {
        "elo_diff":            "Elo rating gap",
        "elo_home_win_prob":   "Elo-based win probability",
        "form_score_diff":     "Recent form differential",
        "xg_diff":             "Expected goals differential",
        "squad_strength_diff": "Squad strength gap",
        "fatigue_diff":        "Fatigue differential",
        "home_missing":        "Key absences (home)",
        "away_missing":        "Key absences (away)",
        "win_rate_diff":       "Win rate differential",
    }

    def fmt_factor(f: dict) -> str:
        label = factor_labels.get(f["feature"], f["feature"].replace("_", " ").title())
        direction = "favours" if f["direction"] == "positive" else "works against"
        return f"{label} {direction} {home_team}"

    pos_text = "; ".join(fmt_factor(f) for f in positive_factors[:3]) if positive_factors else "No strong positive signals"
    neg_text = "; ".join(fmt_factor(f) for f in negative_factors[:3]) if negative_factors else "No notable concerns"

    return (
        f"{outlook}. "
        f"Key supporting factors: {pos_text}. "
        f"Risk factors: {neg_text}. "
        f"Predicted scoreline range: {home_team} {home_prob:.0%} | Draw {draw_prob:.0%} | {away_team} {away_prob:.0%}."
    )


# ---------------------------------------------------------------------------
# Abstract base model
# ---------------------------------------------------------------------------

class BaseModel(ABC):
    """
    Abstract base for all Football Oracle ML models.

    Subclasses implement:
        model_name: str
        model_subdir: str
        train(X, y, **kwargs) → fitted model
        predict(X) → np.ndarray of probabilities
        get_feature_names() → list[str]
    """

    model_name:   str
    model_subdir: str

    def __init__(self) -> None:
        self.logger   = get_logger(self.__class__.__name__)
        self.model    = None          # fitted model (set after train())
        self.version  = self._make_version()
        self.metrics: ModelMetrics | None = None

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        """Fit the model. Sets self.model."""
        ...

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability array. Shape: (n_samples, n_classes)."""
        ...

    @abstractmethod
    def get_feature_names(self) -> list[str]:
        """Return ordered list of feature names this model was trained on."""
        ...

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        X_eval: np.ndarray,
        y_eval: np.ndarray,
        elo_baseline_probs: np.ndarray | None = None,
    ) -> ModelMetrics:
        """
        Compute evaluation metrics on a held-out set.
        Stores result in self.metrics.
        """
        assert self.model is not None, "Model must be trained before evaluation"

        proba = self.predict_proba(X_eval)

        # Binary vs multiclass
        if proba.ndim == 2 and proba.shape[1] == 2:
            y_score = proba[:, 1]
        elif proba.ndim == 2:
            y_score = proba          # multiclass
        else:
            y_score = proba

        # ROC AUC
        try:
            if proba.ndim == 2 and proba.shape[1] > 2:
                auc = roc_auc_score(y_eval, proba, multi_class="ovr", average="macro")
            else:
                auc = roc_auc_score(y_eval, y_score if y_score.ndim == 1 else y_score[:, 1])
        except Exception:
            auc = None

        # Brier score (binary only)
        try:
            if proba.ndim == 2 and proba.shape[1] == 2:
                brier = brier_score_loss(y_eval, proba[:, 1])
            else:
                brier = None
        except Exception:
            brier = None

        # Log loss
        try:
            ll = log_loss(y_eval, proba)
        except Exception:
            ll = None

        # Accuracy
        try:
            y_pred = np.argmax(proba, axis=1) if proba.ndim == 2 else (proba > 0.5).astype(int)
            acc = accuracy_score(y_eval, y_pred)
        except Exception:
            acc = None

        # Calibration (ECE — binary)
        cal_error = None
        try:
            if proba.ndim == 2 and proba.shape[1] == 2:
                frac_pos, mean_pred = calibration_curve(y_eval, proba[:, 1], n_bins=10)
                cal_error = float(np.mean(np.abs(frac_pos - mean_pred)))
        except Exception:
            pass

        # vs Elo baseline (log loss delta)
        vs_elo = None
        if elo_baseline_probs is not None:
            try:
                elo_ll = log_loss(y_eval, elo_baseline_probs)
                model_ll = ll or log_loss(y_eval, proba)
                vs_elo = round(elo_ll - model_ll, 6)   # positive = better than Elo
            except Exception:
                pass

        self.metrics = ModelMetrics(
            model_name=self.model_name,
            model_version=self.version,
            roc_auc=round(auc, 4) if auc is not None else None,
            brier_score=round(brier, 4) if brier is not None else None,
            log_loss_val=round(ll, 5) if ll is not None else None,
            accuracy=round(acc, 4) if acc is not None else None,
            calibration_error=round(cal_error, 4) if cal_error is not None else None,
            vs_elo_baseline=vs_elo,
            n_samples=len(y_eval),
        )

        self.metrics.log_summary(self.logger)
        return self.metrics

    def persist_metrics(self) -> None:
        """Write evaluation metrics to model_performance table."""
        if self.metrics is None:
            self.logger.warning("No metrics to persist — run evaluate() first")
            return
        try:
            s = get_db_session()
            m = self.metrics
            s.execute(
                text("""
                    INSERT INTO model_performance (
                        model_name, model_version, evaluated_at,
                        roc_auc, brier_score, log_loss, accuracy,
                        calibration_error, vs_elo_baseline,
                        metrics_json, n_samples
                    ) VALUES (
                        :mn, :mv, NOW(),
                        :auc, :brier, :ll, :acc,
                        :cal, :elo,
                        :json, :n
                    )
                    ON CONFLICT (model_name, model_version) DO UPDATE SET
                        roc_auc           = EXCLUDED.roc_auc,
                        brier_score       = EXCLUDED.brier_score,
                        log_loss          = EXCLUDED.log_loss,
                        accuracy          = EXCLUDED.accuracy,
                        calibration_error = EXCLUDED.calibration_error,
                        vs_elo_baseline   = EXCLUDED.vs_elo_baseline,
                        metrics_json      = EXCLUDED.metrics_json
                """),
                {
                    "mn":  m.model_name, "mv": m.model_version,
                    "auc": m.roc_auc, "brier": m.brier_score,
                    "ll":  m.log_loss_val, "acc": m.accuracy,
                    "cal": m.calibration_error, "elo": m.vs_elo_baseline,
                    "json":json.dumps(m.to_dict()), "n": m.n_samples,
                },
            )
            s.commit()
            s.close()
        except Exception as e:
            self.logger.error("Failed to persist metrics: %s", e)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self, filename: str | None = None) -> Path:
        """Serialise the fitted model to disk."""
        assert self.model is not None, "Train the model before saving"
        fname = filename or f"{self.model_name}_{self.version}.pkl"
        path  = model_path(self.model_subdir, fname)
        joblib.dump(
            {
                "model":         self.model,
                "version":       self.version,
                "feature_names": self.get_feature_names(),
                "model_name":    self.model_name,
                "saved_at":      datetime.now(timezone.utc).isoformat(),
            },
            path,
        )
        self.logger.info("Model saved → %s", path)
        return path

    @classmethod
    def load(cls, path: Path) -> "BaseModel":
        """Load a previously saved model from disk."""
        artifact = joblib.load(path)
        instance = cls.__new__(cls)
        instance.model   = artifact["model"]
        instance.version = artifact["version"]
        instance.logger  = get_logger(cls.__name__)
        instance.metrics = None
        return instance

    def load_latest(self) -> bool:
        """
        Load the most recently saved version of this model from the models dir.
        Returns True if a model was found and loaded.
        """
        subdir = MODELS_DIR / self.model_subdir
        if not subdir.exists():
            return False

        pkls = sorted(subdir.glob(f"{self.model_name}_*.pkl"), reverse=True)
        if not pkls:
            # Try canonical name
            canon = subdir / f"{self.model_name}.pkl"
            if canon.exists():
                pkls = [canon]

        if not pkls:
            return False

        artifact = joblib.load(pkls[0])
        self.model   = artifact["model"]
        self.version = artifact.get("version", "unknown")
        self.logger.info("Loaded model from %s (version=%s)", pkls[0], self.version)
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_version() -> str:
        return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    def train_test_split_temporal(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.15,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Temporal train/test split — test set is always the most recent data.
        Never shuffles (avoids data leakage from future matches).
        """
        n_test  = max(1, int(len(X) * test_size))
        n_train = len(X) - n_test
        return X[:n_train], X[n_train:], y[:n_train], y[n_train:]
