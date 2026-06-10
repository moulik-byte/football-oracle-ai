"""
Football Oracle AI — Elo Feature Engine
Module 3: Feature Engineering

Produces features derived from the international Elo rating system:
  - Current Elo rating per team (from elo_ratings table)
  - Elo difference between two teams (home − away)
  - Elo-based win probability (logistic model)
  - Elo trajectory (trend over last N matches)
  - Normalised Elo score (0-100 relative to all active teams)

These features feed directly into the Match Prediction Model.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from features.base import (
    BaseFeatureEngine,
    FeatureResult,
    ewm_mean,
    get_logger,
    minmax_scale,
    sigmoid_scale,
    to_index_100,
)

logger = get_logger("elo")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ELO_FLOOR       = 1000.0    # weakest team ever assigned
ELO_CEILING     = 2200.0    # highest realistic international Elo
ELO_AVERAGE     = 1500.0    # global starting rating
HOME_ADVANTAGE  = 100.0     # Elo points (mirrors fixtures_loader)
TRAJECTORY_WINDOW = 10      # last N matches for Elo trend


# ---------------------------------------------------------------------------
# Elo Feature Engine
# ---------------------------------------------------------------------------

class EloFeatureEngine(BaseFeatureEngine):
    """
    Computes Elo-based features for teams and match pairs.

    Usage:
        engine = EloFeatureEngine()

        # Single team features
        result = engine.compute(team_id=5, as_of_date=date(2022, 11, 20))

        # Match pair features (home_team vs away_team)
        result = engine.compute_match_features(
            home_team_id=5,
            away_team_id=12,
            as_of_date=date(2022, 11, 20),
            neutral_venue=False,
        )

        # All teams
        results = engine.compute_all(as_of_date=date.today())
    """

    engine_name = "elo"

    # ------------------------------------------------------------------
    # Single team compute
    # ------------------------------------------------------------------

    def compute(
        self,
        entity_id: int,
        as_of_date: date,
        **kwargs,
    ) -> FeatureResult:
        """Compute Elo features for one team as of a date."""
        with self.session() as s:
            return self._compute_team_elo(s, entity_id, as_of_date)

    def _compute_team_elo(
        self,
        session: Session,
        team_id: int,
        as_of_date: date,
    ) -> FeatureResult:
        # Current Elo (most recent rating on or before as_of_date)
        row = session.execute(
            text("""
                SELECT elo_after, rating_date
                FROM elo_ratings
                WHERE team_id = :tid
                  AND rating_date <= :dt
                  AND source_name = 'derived'
                ORDER BY rating_date DESC, id DESC
                LIMIT 1
            """),
            {"tid": team_id, "dt": as_of_date},
        ).fetchone()

        current_elo  = float(row[0]) if row else ELO_AVERAGE
        last_elo_date = row[1] if row else None

        # Elo history for trajectory (last N matches)
        history = session.execute(
            text("""
                SELECT elo_after, elo_before, match_result, rating_date
                FROM elo_ratings
                WHERE team_id = :tid
                  AND rating_date <= :dt
                  AND source_name = 'derived'
                ORDER BY rating_date DESC, id DESC
                LIMIT :n
            """),
            {"tid": team_id, "dt": as_of_date, "n": TRAJECTORY_WINDOW},
        ).fetchall()

        elo_values = [float(r[0]) for r in history]
        elo_changes = [float(r[0]) - float(r[1]) for r in history]

        # Trajectory: EWM of recent Elo changes (positive = improving)
        elo_trend = ewm_mean(elo_changes[::-1], alpha=0.4) if elo_changes else 0.0

        # Win rate from recent matches
        results = [r[2] for r in history if r[2] in ("W", "D", "L")]
        recent_wins   = results.count("W")
        recent_draws  = results.count("D")
        recent_losses = results.count("L")
        n_recent      = len(results) or 1

        # Global Elo percentile (relative to all active teams)
        percentile = self._elo_percentile(session, current_elo, as_of_date)

        # Normalised 0-100 score
        elo_index = to_index_100(current_elo, ELO_FLOOR, ELO_CEILING)

        features = {
            "elo":                  round(current_elo, 2),
            "elo_index":            elo_index,
            "elo_trend":            round(elo_trend, 4),
            "elo_percentile":       round(percentile, 4),
            "elo_vs_average":       round(current_elo - ELO_AVERAGE, 2),
            "recent_wins":          recent_wins,
            "recent_draws":         recent_draws,
            "recent_losses":        recent_losses,
            "recent_win_rate":      round(recent_wins / n_recent, 4),
            "matches_in_window":    len(results),
        }

        return FeatureResult(
            entity_type="team",
            entity_id=team_id,
            as_of_date=as_of_date,
            features=features,
            metadata={"last_elo_date": str(last_elo_date), "window": TRAJECTORY_WINDOW},
        )

    # ------------------------------------------------------------------
    # Match pair features
    # ------------------------------------------------------------------

    def compute_match_features(
        self,
        home_team_id: int,
        away_team_id: int,
        as_of_date: date,
        neutral_venue: bool = False,
    ) -> FeatureResult:
        """
        Compute Elo differential features for a specific match.
        These are the features used directly by the Match Prediction Model.
        """
        with self.session() as s:
            home = self._compute_team_elo(s, home_team_id, as_of_date)
            away = self._compute_team_elo(s, away_team_id, as_of_date)

        elo_home = home.features["elo"]
        elo_away = away.features["elo"]
        advantage = 0.0 if neutral_venue else HOME_ADVANTAGE

        elo_diff = elo_home - elo_away + advantage

        # Logistic win probability from Elo difference
        home_win_prob_elo = self._elo_win_prob(elo_home, elo_away, advantage)
        away_win_prob_elo = self._elo_win_prob(elo_away, elo_home, 0.0)
        draw_prob_elo     = max(0.0, 1.0 - home_win_prob_elo - away_win_prob_elo)

        features = {
            # Raw values
            "home_elo":               elo_home,
            "away_elo":               elo_away,
            "elo_diff":               round(elo_diff, 2),
            "elo_diff_raw":           round(elo_home - elo_away, 2),

            # Trends
            "home_elo_trend":         home.features["elo_trend"],
            "away_elo_trend":         away.features["elo_trend"],
            "elo_trend_diff":         round(
                home.features["elo_trend"] - away.features["elo_trend"], 4
            ),

            # Percentile gap
            "home_elo_percentile":    home.features["elo_percentile"],
            "away_elo_percentile":    away.features["elo_percentile"],
            "elo_percentile_diff":    round(
                home.features["elo_percentile"] - away.features["elo_percentile"], 4
            ),

            # Baseline probabilities (Elo-only — used as model feature AND benchmark)
            "elo_home_win_prob":      round(home_win_prob_elo, 4),
            "elo_draw_prob":          round(draw_prob_elo, 4),
            "elo_away_win_prob":      round(away_win_prob_elo, 4),

            # Normalised
            "home_elo_index":         home.features["elo_index"],
            "away_elo_index":         away.features["elo_index"],

            # Context
            "neutral_venue":          int(neutral_venue),
        }

        return FeatureResult(
            entity_type="match",
            entity_id=0,   # populated by match ID when building full feature set
            as_of_date=as_of_date,
            features=features,
            metadata={
                "home_team_id": home_team_id,
                "away_team_id": away_team_id,
                "neutral_venue": neutral_venue,
            },
        )

    # ------------------------------------------------------------------
    # Bulk compute for all active teams
    # ------------------------------------------------------------------

    def compute_all(self, as_of_date: date, **kwargs) -> list[FeatureResult]:
        """Compute and persist Elo features for all active teams."""
        with self.session() as s:
            team_ids = [
                r[0] for r in s.execute(
                    text("SELECT id FROM teams WHERE is_active = TRUE ORDER BY id")
                ).fetchall()
            ]

        results = []
        for team_id in team_ids:
            try:
                result = self.compute(team_id, as_of_date)
                with self.session() as s:
                    self.write_to_db(s, result)
                results.append(result)
            except Exception as e:
                self.logger.warning("Elo features failed for team %d: %s", team_id, e)

        return results

    # ------------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------------

    def write_to_db(self, session: Session, result: FeatureResult) -> None:
        """
        Elo features are already stored in the elo_ratings table.
        This method writes the computed index and trend into team_form
        as supplementary columns. The canonical Elo is in elo_ratings.
        """
        features = result.features
        session.execute(
            text("""
                INSERT INTO team_form (
                    team_id, as_of_date, window_matches,
                    form_score,
                    wins, draws, losses
                ) VALUES (
                    :tid, :dt, :wm,
                    :fs,
                    :w, :d, :l
                )
                ON CONFLICT (team_id, as_of_date, window_matches) DO UPDATE SET
                    form_score = EXCLUDED.form_score,
                    wins       = EXCLUDED.wins,
                    draws      = EXCLUDED.draws,
                    losses     = EXCLUDED.losses,
                    updated_at = NOW()
            """),
            {
                "tid": result.entity_id,
                "dt":  result.as_of_date,
                "wm":  TRAJECTORY_WINDOW,
                "fs":  features.get("elo_index"),
                "w":   features.get("recent_wins", 0),
                "d":   features.get("recent_draws", 0),
                "l":   features.get("recent_losses", 0),
            },
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _elo_win_prob(elo_a: float, elo_b: float, advantage: float = 0.0) -> float:
        """
        Probability that team A beats team B.
        Standard Elo formula with optional home advantage.
        """
        return 1.0 / (1.0 + 10 ** ((elo_b - elo_a - advantage) / 400.0))

    def _elo_percentile(
        self,
        session: Session,
        elo: float,
        as_of_date: date,
    ) -> float:
        """
        Fraction of active teams with a lower current Elo than this team.
        Returns 0.0–1.0.
        """
        row = session.execute(
            text("""
                WITH latest AS (
                    SELECT DISTINCT ON (team_id)
                        team_id, elo_after
                    FROM elo_ratings
                    WHERE rating_date <= :dt AND source_name = 'derived'
                    ORDER BY team_id, rating_date DESC, id DESC
                )
                SELECT
                    COUNT(*) FILTER (WHERE elo_after < :elo)::float / NULLIF(COUNT(*), 0)
                FROM latest
            """),
            {"dt": as_of_date, "elo": elo},
        ).fetchone()
        return float(row[0]) if row and row[0] is not None else 0.5
