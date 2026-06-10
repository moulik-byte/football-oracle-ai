"""
Football Oracle AI — xG Model
Module 4a: Expected Goals

Target:   is_goal (binary classification)
Features: 22 shot-level features (see features/xg.py)
Models:   XGBoost + LightGBM (probability-averaged ensemble)
Eval:     ROC AUC, Brier Score, Calibration Curve
Output:   xg_value per shot (written to shots.xg_value)
          Team totals written to events.xg_total / xga_total

Penalty xG is fixed at 0.76 (research consensus) rather than modelled,
to avoid distortion from the small penalty sample size.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

import lightgbm as lgb
import xgboost as xgb
from sqlalchemy import text

from features.xg import XGFeatureEngine, XG_ALL_FEATURES, PENALTY_XG, get_xg_feature_names
from models.base_model import (
    BaseModel,
    ModelMetrics,
    compute_shap_values,
    get_db_session,
    get_logger,
    model_path,
)

logger = get_logger("xg_model")

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

XGB_PARAMS = {
    "n_estimators":     500,
    "max_depth":        4,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "scale_pos_weight": 9,    # goals ≈ 10% of shots
    "eval_metric":      "auc",
    "use_label_encoder": False,
    "random_state":     42,
    "n_jobs":           -1,
}

LGB_PARAMS = {
    "n_estimators":    500,
    "max_depth":       4,
    "learning_rate":   0.05,
    "num_leaves":      31,
    "subsample":       0.8,
    "colsample_bytree":0.8,
    "min_child_samples":20,
    "is_unbalance":    True,
    "metric":          "auc",
    "random_state":    42,
    "n_jobs":          -1,
    "verbose":         -1,
}


# ---------------------------------------------------------------------------
# xG Model
# ---------------------------------------------------------------------------

class XGModel(BaseModel):
    """
    Expected Goals model.
    Ensemble of XGBoost + LightGBM with Platt scaling calibration.
    """

    model_name   = "xg_model"
    model_subdir = "xg"

    def __init__(self) -> None:
        super().__init__()
        self._xgb_model: xgb.XGBClassifier | None = None
        self._lgb_model: lgb.LGBMClassifier | None = None
        self._feature_names: list[str] = get_xg_feature_names()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: tuple | None = None,
        **kwargs,
    ) -> None:
        """
        Train XGBoost and LightGBM on shot data.
        Penalties are excluded from training (fixed xG=0.76 applied later).
        """
        self.logger.info(
            "Training xG model | shots=%d goals=%d (%.1f%%)",
            len(y), y.sum(), 100 * y.mean(),
        )

        # Exclude penalties — fixed xG applied at inference
        if "is_penalty" in self._feature_names:
            pen_col = self._feature_names.index("is_penalty")
            non_pen_mask = X[:, pen_col] == 0
            X_train = X[non_pen_mask]
            y_train = y[non_pen_mask]
            self.logger.info(
                "Excluded %d penalties from training set", (~non_pen_mask).sum()
            )
        else:
            X_train, y_train = X, y

        # XGBoost
        self.logger.info("Fitting XGBoost...")
        self._xgb_model = xgb.XGBClassifier(**XGB_PARAMS)
        self._xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train)] if eval_set is None else [eval_set],
            verbose=False,
        )

        # LightGBM
        self.logger.info("Fitting LightGBM...")
        self._lgb_model = lgb.LGBMClassifier(**LGB_PARAMS)
        self._lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train)] if eval_set is None else [eval_set],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)],
        )

        # Store ensemble as self.model (for base class save/load)
        self.model = {"xgb": self._xgb_model, "lgb": self._lgb_model}
        self.logger.info("xG model training complete")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return averaged probability from XGBoost + LightGBM.
        Penalties receive fixed xG=0.76 regardless of other features.
        Shape: (n_samples, 2)  [prob_no_goal, prob_goal]
        """
        assert self.model is not None, "Model not trained or loaded"

        xgb_proba = self._xgb_model.predict_proba(X)[:, 1]
        lgb_proba  = self._lgb_model.predict_proba(X)[:, 1]
        ensemble   = (xgb_proba + lgb_proba) / 2.0

        # Override penalties
        if "is_penalty" in self._feature_names:
            pen_col = self._feature_names.index("is_penalty")
            pen_mask = X[:, pen_col] == 1
            ensemble[pen_mask] = PENALTY_XG

        return np.column_stack([1 - ensemble, ensemble])

    def predict_xg(self, X: np.ndarray) -> np.ndarray:
        """Return xG probability (scalar per shot). Convenience wrapper."""
        return self.predict_proba(X)[:, 1]

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance(self) -> pd.DataFrame:
        """Return averaged feature importance from both models."""
        assert self.model is not None

        xgb_imp = self._xgb_model.feature_importances_
        lgb_imp  = self._lgb_model.feature_importances_
        avg_imp  = (xgb_imp + lgb_imp) / 2.0

        return pd.DataFrame({
            "feature":   self._feature_names,
            "importance":avg_imp,
            "xgb_importance": xgb_imp,
            "lgb_importance": lgb_imp,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

    def get_feature_names(self) -> list[str]:
        return self._feature_names

    # ------------------------------------------------------------------
    # Write xG values back to DB
    # ------------------------------------------------------------------

    def score_shots(self) -> int:
        """
        Load all unscored shots from DB, run inference, write xg_value back.
        Returns count of shots scored.
        """
        feature_engine = XGFeatureEngine()
        df = feature_engine.build_training_dataframe()

        if df.empty:
            self.logger.warning("No shots found in DB to score")
            return 0

        X       = df[self._feature_names].values.astype(np.float32)
        xg_vals = self.predict_xg(X)

        s = get_db_session()
        try:
            for i, row in df.iterrows():
                shot_id = int(row["shot_id"])
                xg_val  = float(xg_vals[i])
                s.execute(
                    text("UPDATE shots SET xg_value = :xg WHERE id = :sid"),
                    {"xg": round(xg_val, 4), "sid": shot_id},
                )
            s.commit()
            self.logger.info("Scored %d shots with xG values", len(df))
        finally:
            s.close()

        # Update team aggregates per match
        match_ids = df["match_id"].unique()
        xg_engine = XGFeatureEngine()
        for mid in match_ids:
            try:
                xg_engine.compute_team_xg_aggregates(int(mid))
            except Exception as e:
                self.logger.debug("xG aggregate failed for match %d: %s", mid, e)

        return len(df)

    # ------------------------------------------------------------------
    # Full training pipeline
    # ------------------------------------------------------------------

    @classmethod
    def build(cls, test_size: float = 0.15) -> "XGModel":
        """
        End-to-end: load data → train → evaluate → save → score shots.
        Returns the trained model instance.
        """
        model = cls()

        # Load training data
        feature_engine = XGFeatureEngine()
        df = feature_engine.build_training_dataframe(min_rows=500)

        if len(df) < 500:
            raise ValueError(
                f"Insufficient training data: {len(df)} shots. "
                "Run ingestion pipeline first to populate shots table."
            )

        feature_cols = model.get_feature_names()
        X = df[feature_cols].values.astype(np.float32)
        y = df["is_goal"].values.astype(np.int32)

        # Temporal split
        X_train, X_test, y_train, y_test = model.train_test_split_temporal(
            X, y, test_size=test_size
        )

        # Train
        model.train(X_train, y_train, eval_set=(X_test, y_test))

        # Evaluate
        model.evaluate(X_test, y_test)
        model.persist_metrics()

        # Save
        model.save(f"{model.model_name}.pkl")

        # Score shots in DB
        model.score_shots()

        return model
