"""
Football Oracle AI — Match Prediction Model
Module 4e: Match Outcome Prediction

Target:   Win / Draw / Loss (3-class)
Features: 32 match-level features from features/pipeline.py
Models:   LightGBM + CatBoost + XGBoost → Stacking Ensemble (logistic meta-learner)
Eval:     ROC AUC (macro OvR), Log Loss, Accuracy, vs Elo baseline
Output:   home_win_prob, draw_prob, away_win_prob → predictions table
          SHAP values + NL explanation per prediction
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize

import catboost as cb
import lightgbm as lgb
import xgboost as xgb
from sqlalchemy import text

from features.pipeline import FeaturePipeline, MATCH_FEATURE_NAMES
from models.base_model import (
    BaseModel,
    ModelMetrics,
    compute_shap_values,
    generate_nl_explanation,
    get_db_session,
    get_logger,
    model_path,
    shap_to_factors,
)

logger = get_logger("match_prediction")

# ---------------------------------------------------------------------------
# Label encoding: 0=home_win, 1=draw, 2=away_win
# ---------------------------------------------------------------------------

OUTCOME_TO_INT = {"home_win": 0, "draw": 1, "away_win": 2}
INT_TO_OUTCOME = {v: k for k, v in OUTCOME_TO_INT.items()}

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

LGB_PARAMS = {
    "n_estimators":     600,
    "max_depth":        5,
    "learning_rate":    0.03,
    "num_leaves":       31,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "class_weight":     "balanced",
    "random_state":     42,
    "verbose":          -1,
    "n_jobs":           -1,
}

XGB_PARAMS = {
    "n_estimators":     600,
    "max_depth":        5,
    "learning_rate":    0.03,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "objective":        "multi:softprob",
    "num_class":        3,
    "eval_metric":      "mlogloss",
    "use_label_encoder": False,
    "random_state":     42,
    "n_jobs":           -1,
}

CB_PARAMS = {
    "iterations":       600,
    "depth":            5,
    "learning_rate":    0.03,
    "loss_function":    "MultiClass",
    "classes_count":    3,
    "random_seed":      42,
    "verbose":          False,
}

META_PARAMS = {
    "C":            1.0,
    "max_iter":     500,
    "random_state": 42,
}

N_FOLDS = 5   # for stacking OOF


# ---------------------------------------------------------------------------
# Match Prediction Model
# ---------------------------------------------------------------------------

class MatchPredictionModel(BaseModel):
    """
    3-class stacking ensemble for match outcome prediction.

    Architecture:
      Level 0: LightGBM, CatBoost, XGBoost (trained on full training set)
      Level 1: Logistic Regression meta-learner (trained on OOF predictions)

    Prediction flow:
      raw features → [LGB | CB | XGB] → 9 OOF probs → LogReg → final 3 probs
    """

    model_name   = "match_prediction"
    model_subdir = "match_prediction"

    def __init__(self) -> None:
        super().__init__()
        self._lgb: lgb.LGBMClassifier | None = None
        self._xgb: xgb.XGBClassifier  | None = None
        self._cb:  cb.CatBoostClassifier | None = None
        self._meta: LogisticRegression | None = None
        self._feature_names: list[str] = list(MATCH_FEATURE_NAMES)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        """
        Train stacking ensemble via OOF (out-of-fold) predictions.
        Level 0 models are fit on all training data after OOF phase.
        """
        self.logger.info(
            "Training match prediction model | matches=%d classes=%s",
            len(y), dict(zip(*np.unique(y, return_counts=True)))
        )

        n_classes = 3
        n         = len(y)
        oof_preds = np.zeros((n, n_classes * 3))   # 3 models × 3 classes

        kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=False)

        # ---- OOF phase ----
        for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y)):
            self.logger.info("  Fold %d/%d", fold + 1, N_FOLDS)
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]

            # LightGBM
            lgb_f = lgb.LGBMClassifier(**LGB_PARAMS)
            lgb_f.fit(X_tr, y_tr,
                      eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(period=-1)])
            oof_preds[val_idx, :3] = lgb_f.predict_proba(X_val)

            # XGBoost
            xgb_f = xgb.XGBClassifier(**XGB_PARAMS)
            xgb_f.fit(X_tr, y_tr,
                      eval_set=[(X_val, y_val)],
                      verbose=False)
            oof_preds[val_idx, 3:6] = xgb_f.predict_proba(X_val)

            # CatBoost
            cb_f = cb.CatBoostClassifier(**CB_PARAMS)
            cb_f.fit(X_tr, y_tr,
                     eval_set=(X_val, y_val),
                     use_best_model=True)
            oof_preds[val_idx, 6:9] = cb_f.predict_proba(X_val)

        # ---- Meta-learner ----
        self.logger.info("Training meta-learner on OOF predictions")
        self._meta = LogisticRegression(**META_PARAMS)
        self._meta.fit(oof_preds, y)

        # ---- Refit level-0 on full training data ----
        self.logger.info("Refitting level-0 models on full training set")

        self._lgb = lgb.LGBMClassifier(**LGB_PARAMS)
        self._lgb.fit(X, y, callbacks=[lgb.log_evaluation(period=-1)])

        self._xgb = xgb.XGBClassifier(**XGB_PARAMS)
        self._xgb.fit(X, y, verbose=False)

        self._cb = cb.CatBoostClassifier(**CB_PARAMS)
        self._cb.fit(X, y)

        self.model = {
            "lgb": self._lgb, "xgb": self._xgb,
            "cb":  self._cb,  "meta": self._meta,
        }
        self.logger.info("Match prediction model training complete")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return shape (n, 3): [home_win_prob, draw_prob, away_win_prob].
        """
        assert self.model is not None

        lgb_p = self._lgb.predict_proba(X)   # (n, 3)
        xgb_p = self._xgb.predict_proba(X)   # (n, 3)
        cb_p  = self._cb.predict_proba(X)    # (n, 3)

        stack = np.hstack([lgb_p, xgb_p, cb_p])   # (n, 9)
        return self._meta.predict_proba(stack)      # (n, 3)

    def predict_match(
        self,
        home_team_id: int,
        away_team_id: int,
        as_of_date: date,
        neutral_venue: bool = False,
        home_team_name: str = "Home",
        away_team_name: str = "Away",
    ) -> dict[str, Any]:
        """
        End-to-end prediction for a single match.
        Assembles features, runs model, computes SHAP, generates explanation.
        Returns a dict ready for the predictions table and API response.
        """
        # Build features
        pipeline = FeaturePipeline()
        feature_result, X = pipeline.build_match_features(
            home_team_id, away_team_id, as_of_date, neutral_venue
        )

        # Predict
        proba = self.predict_proba(X.reshape(1, -1))[0]
        home_win_prob = float(proba[OUTCOME_TO_INT["home_win"]])
        draw_prob     = float(proba[OUTCOME_TO_INT["draw"]])
        away_win_prob = float(proba[OUTCOME_TO_INT["away_win"]])

        # SHAP (use LightGBM — fastest tree explainer)
        try:
            import shap as shap_lib
            explainer  = shap_lib.TreeExplainer(self._lgb)
            shap_vals  = explainer.shap_values(X.reshape(1, -1))
            # Use home_win class SHAP values
            sv_home    = np.array(shap_vals[0][0]) if isinstance(shap_vals, list) else shap_vals[0]
            pos_factors, neg_factors = shap_to_factors(sv_home, self._feature_names, top_n=5)
            shap_dict  = {
                self._feature_names[i]: round(float(sv_home[i]), 4)
                for i in range(len(self._feature_names))
            }
        except Exception as e:
            logger.debug("SHAP computation failed: %s", e)
            pos_factors = neg_factors = []
            shap_dict   = {}

        # Natural language explanation
        nl = generate_nl_explanation(
            home_team_name, away_team_name,
            home_win_prob, draw_prob, away_win_prob,
            pos_factors, neg_factors,
        )

        return {
            "home_win_prob":         round(home_win_prob, 4),
            "draw_prob":             round(draw_prob, 4),
            "away_win_prob":         round(away_win_prob, 4),
            "feature_snapshot":      feature_result.to_snapshot(),
            "shap_values":           shap_dict,
            "nl_explanation":        nl,
            "key_positive_factors":  pos_factors,
            "key_negative_factors":  neg_factors,
            "model_version":         self.version,
            "predicted_at":          datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------
    # Write prediction to DB
    # ------------------------------------------------------------------

    def write_prediction(self, match_id: int, prediction: dict) -> int:
        """Insert prediction into predictions table. Returns prediction id."""
        s = get_db_session()
        try:
            row = s.execute(
                text("""
                    INSERT INTO predictions (
                        match_id,
                        home_win_prob, draw_prob, away_win_prob,
                        feature_snapshot, shap_values, nl_explanation,
                        key_positive_factors, key_negative_factors,
                        model_version, predicted_at
                    ) VALUES (
                        :mid,
                        :hw, :dp, :aw,
                        :fs, :shap, :nl,
                        :pos, :neg,
                        :mv, :pa
                    )
                    RETURNING id
                """),
                {
                    "mid": match_id,
                    "hw":  prediction["home_win_prob"],
                    "dp":  prediction["draw_prob"],
                    "aw":  prediction["away_win_prob"],
                    "fs":  json.dumps(prediction["feature_snapshot"]),
                    "shap":json.dumps(prediction["shap_values"]),
                    "nl":  prediction["nl_explanation"],
                    "pos": json.dumps(prediction["key_positive_factors"]),
                    "neg": json.dumps(prediction["key_negative_factors"]),
                    "mv":  prediction["model_version"],
                    "pa":  prediction["predicted_at"],
                },
            )
            pred_id = row.fetchone()[0]
            s.commit()
            return pred_id
        finally:
            s.close()

    def get_feature_names(self) -> list[str]:
        return self._feature_names

    # ------------------------------------------------------------------
    # Dataset builder
    # ------------------------------------------------------------------

    @staticmethod
    def build_training_dataset() -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Build match-level training data from the DB.
        Returns (X, y, feature_names).
        y: 0=home_win, 1=draw, 2=away_win
        """
        s = get_db_session()
        try:
            rows = s.execute(
                text("""
                    SELECT
                        m.id,
                        m.home_team_id,
                        m.away_team_id,
                        m.match_date,
                        m.neutral_venue,
                        m.home_score,
                        m.away_score
                    FROM matches m
                    WHERE m.status = 'completed'
                      AND m.home_score IS NOT NULL
                      AND m.away_score IS NOT NULL
                    ORDER BY m.match_date ASC
                """)
            ).fetchall()
        finally:
            s.close()

        logger.info("Building match feature dataset from %d completed matches", len(rows))

        pipeline = FeaturePipeline()
        X_rows, y_rows = [], []

        for row in rows:
            mid, home_id, away_id, match_date, neutral, hs, as_ = row
            try:
                _, vec = pipeline.build_match_features(
                    home_id, away_id, match_date, bool(neutral)
                )

                if hs > as_:
                    label = OUTCOME_TO_INT["home_win"]
                elif hs == as_:
                    label = OUTCOME_TO_INT["draw"]
                else:
                    label = OUTCOME_TO_INT["away_win"]

                X_rows.append(vec)
                y_rows.append(label)
            except Exception as e:
                logger.debug("Skipping match %d: %s", mid, e)

        X = np.array(X_rows, dtype=np.float32)
        y = np.array(y_rows, dtype=np.int32)
        logger.info("Dataset ready: %d matches", len(y))
        return X, y, MATCH_FEATURE_NAMES

    # ------------------------------------------------------------------
    # Full training pipeline
    # ------------------------------------------------------------------

    @classmethod
    def build(cls, test_size: float = 0.15) -> "MatchPredictionModel":
        """End-to-end: load data → train → evaluate → save."""
        model = cls()

        X, y, feature_names = cls.build_training_dataset()
        if len(y) < 100:
            raise ValueError(
                f"Insufficient training data: {len(y)} matches. "
                "Need at least 100 completed matches."
            )

        X_train, X_test, y_train, y_test = model.train_test_split_temporal(
            X, y, test_size=test_size
        )

        # Compute Elo baseline probabilities for vs_elo benchmark
        elo_col_hw = MATCH_FEATURE_NAMES.index("elo_home_win_prob")
        elo_col_dp = MATCH_FEATURE_NAMES.index("elo_draw_prob")
        elo_col_aw = MATCH_FEATURE_NAMES.index("elo_away_win_prob")
        elo_baseline = X_test[:, [elo_col_hw, elo_col_dp, elo_col_aw]]

        model.train(X_train, y_train)
        model.evaluate(X_test, y_test, elo_baseline_probs=elo_baseline)
        model.persist_metrics()
        model.save(f"{model.model_name}.pkl")

        return model
