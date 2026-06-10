"""
Football Oracle AI — Feature Pipeline Orchestrator
Module 3: Feature Engineering

Runs all five feature engines in dependency order for a given date.
Also assembles the full match feature vector used by the Match Prediction Model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

import numpy as np

from features.base import FeatureResult, get_logger
from features.elo import EloFeatureEngine
from features.fatigue import FatigueEngine
from features.form import PlayerFormEngine, TeamFormEngine
from features.squad import SquadEngine
from features.xg import XGFeatureEngine

logger = get_logger("pipeline")

# ---------------------------------------------------------------------------
# Full match feature vector definition
# ---------------------------------------------------------------------------
# The Match Prediction Model expects these features in this exact order.
# Any change here must be reflected in the model training code (Module 4e).

MATCH_FEATURE_NAMES = [
    # Elo features
    "elo_diff",
    "elo_diff_raw",
    "elo_trend_diff",
    "elo_percentile_diff",
    "elo_home_win_prob",
    "elo_draw_prob",
    "elo_away_win_prob",
    "home_elo_index",
    "away_elo_index",
    "neutral_venue",

    # Team form (5-match window)
    "home_form_score",
    "away_form_score",
    "form_score_diff",
    "home_win_rate",
    "away_win_rate",
    "win_rate_diff",
    "home_goals_per_game",
    "away_goals_per_game",
    "home_conceded_per_game",
    "away_conceded_per_game",

    # xG form
    "home_xg_for_avg",
    "away_xg_for_avg",
    "home_xg_against_avg",
    "away_xg_against_avg",
    "xg_diff",
    "xga_diff",

    # Squad
    "squad_strength_diff",
    "avg_quality_diff",
    "fatigue_diff",
    "home_missing",
    "away_missing",
    "missing_diff",
]


# ---------------------------------------------------------------------------
# Feature pipeline
# ---------------------------------------------------------------------------

@dataclass
class FeaturePipelineReport:
    started_at:    datetime
    finished_at:   datetime | None = None
    engines_run:   list[str] = field(default_factory=list)
    results_count: dict[str, int] = field(default_factory=dict)
    errors:        list[str] = field(default_factory=list)
    success:       bool = True

    @property
    def duration_seconds(self) -> float | None:
        if self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None


class FeaturePipeline:
    """
    Orchestrates all five feature engines for daily feature computation.

    Run order (dependency-aware):
      1. EloFeatureEngine      — no dependencies
      2. TeamFormEngine        — requires matches + events
      3. PlayerFormEngine      — requires player_form (window=1 from FBref)
      4. FatigueEngine         — requires player_form (window=1)
      5. SquadEngine           — requires player_form + fatigue
      6. XGFeatureEngine       — requires shots (training data only)

    Usage:
        pipeline = FeaturePipeline()
        report = pipeline.run(as_of_date=date.today())
    """

    def __init__(self) -> None:
        self.elo_engine    = EloFeatureEngine()
        self.form_engine   = TeamFormEngine()
        self.player_engine = PlayerFormEngine()
        self.fatigue_engine = FatigueEngine()
        self.squad_engine  = SquadEngine()
        self.xg_engine     = XGFeatureEngine()

    def run(self, as_of_date: date | None = None) -> FeaturePipelineReport:
        target_date = as_of_date or date.today()
        started_at  = datetime.now(timezone.utc)

        logger.info("=" * 60)
        logger.info("FEATURE PIPELINE START | as_of=%s", target_date)

        report = FeaturePipelineReport(started_at=started_at)

        steps = [
            ("EloFeatureEngine",   self.elo_engine),
            ("TeamFormEngine",     self.form_engine),
            ("PlayerFormEngine",   self.player_engine),
            ("FatigueEngine",      self.fatigue_engine),
            ("SquadEngine",        self.squad_engine),
        ]

        for name, engine in steps:
            logger.info("Running %s", name)
            try:
                results = engine.run(as_of_date=target_date)
                report.engines_run.append(name)
                report.results_count[name] = len(results)
                logger.info("%s complete: %d results", name, len(results))
            except Exception as e:
                msg = f"{name} failed: {e}"
                logger.exception(msg)
                report.errors.append(msg)
                report.success = False

        report.finished_at = datetime.now(timezone.utc)
        logger.info(
            "FEATURE PIPELINE COMPLETE | duration=%.1fs success=%s",
            report.duration_seconds or 0,
            report.success,
        )
        logger.info("=" * 60)

        return report

    # ------------------------------------------------------------------
    # Match feature assembly (used at inference time)
    # ------------------------------------------------------------------

    def build_match_features(
        self,
        home_team_id: int,
        away_team_id: int,
        as_of_date: date,
        neutral_venue: bool = False,
    ) -> tuple[FeatureResult, np.ndarray]:
        """
        Assemble the full feature vector for a single match prediction.

        Returns:
            (FeatureResult, np.ndarray)
            FeatureResult carries all features for SHAP explainability.
            ndarray is the model-ready feature vector.
        """
        # 1. Elo
        elo = self.elo_engine.compute_match_features(
            home_team_id, away_team_id, as_of_date, neutral_venue
        )

        # 2. Team form (5-match window)
        home_form = self.form_engine.compute(home_team_id, as_of_date, window=5)
        away_form = self.form_engine.compute(away_team_id, as_of_date, window=5)

        # 3. Squad
        squad = self.squad_engine.compute_match_features(
            home_team_id, away_team_id, as_of_date
        )

        # Merge all features into a single dict
        hf = home_form.features
        af = away_form.features
        ef = elo.features
        sf = squad.features

        all_features: dict[str, Any] = {
            **ef,
            "home_form_score":       hf.get("form_score", 50.0),
            "away_form_score":       af.get("form_score", 50.0),
            "form_score_diff":       round(
                (hf.get("form_score") or 50.0) - (af.get("form_score") or 50.0), 2
            ),
            "home_win_rate":         hf.get("win_rate", 0.0),
            "away_win_rate":         af.get("win_rate", 0.0),
            "win_rate_diff":         round(
                (hf.get("win_rate") or 0.0) - (af.get("win_rate") or 0.0), 4
            ),
            "home_goals_per_game":   hf.get("goals_per_game", 0.0),
            "away_goals_per_game":   af.get("goals_per_game", 0.0),
            "home_conceded_per_game":hf.get("conceded_per_game", 0.0),
            "away_conceded_per_game":af.get("conceded_per_game", 0.0),
            "home_xg_for_avg":       hf.get("xg_for_avg") or 0.0,
            "away_xg_for_avg":       af.get("xg_for_avg") or 0.0,
            "home_xg_against_avg":   hf.get("xg_against_avg") or 0.0,
            "away_xg_against_avg":   af.get("xg_against_avg") or 0.0,
            "xg_diff":               round(
                (hf.get("xg_for_avg") or 0.0) - (af.get("xg_for_avg") or 0.0), 4
            ),
            "xga_diff":              round(
                (hf.get("xg_against_avg") or 0.0) - (af.get("xg_against_avg") or 0.0), 4
            ),
            **sf,
        }

        result = FeatureResult(
            entity_type="match",
            entity_id=0,
            as_of_date=as_of_date,
            features=all_features,
            metadata={
                "home_team_id": home_team_id,
                "away_team_id": away_team_id,
                "neutral_venue": neutral_venue,
            },
        )

        # Build numpy vector in canonical order
        vector = result.to_vector(MATCH_FEATURE_NAMES)

        return result, vector
