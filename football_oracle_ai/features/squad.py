"""
Football Oracle AI — Squad Feature Engine
Module 3: Feature Engineering

Computes Squad Strength Score (0-100) for each team by aggregating:
  - Available vs missing players
  - Average squad quality (from player form indices)
  - Form-adjusted quality (quality weighted by current form)
  - Team-level fatigue differential vs opponent

Inputs:
  - player_form table (form_index per player)
  - fatigue table (fatigue_score per player)
  - matches table (upcoming match context)

Output → squad_availability table:
  - available_players
  - missing_players
  - avg_squad_quality
  - form_adjusted_quality
  - squad_strength_score (0-100)

Also produces match-level squad differential features for the
Match Prediction Model (home_squad_score - away_squad_score).
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from features.base import (
    BaseFeatureEngine,
    FeatureResult,
    get_logger,
    to_index_100,
)
from features.fatigue import FatigueEngine

logger = get_logger("squad")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Minimum players to form a squad for calculation
MIN_SQUAD_SIZE = 11

# Quality score bounds (player form index is already 0-100)
QUALITY_MIN = 0.0
QUALITY_MAX = 100.0

# Position groups (used for positional quality breakdown)
POSITION_GROUPS = {
    "GK":  ["GK", "goalkeeper"],
    "DEF": ["DEF", "CB", "RB", "LB", "WB", "defender"],
    "MID": ["MID", "CM", "DM", "AM", "midfielder"],
    "FWD": ["FWD", "ST", "LW", "RW", "forward", "winger"],
}

# Squad quality weights by position (attacking-weighted for international play)
POSITION_WEIGHTS = {
    "GK":  0.12,
    "DEF": 0.28,
    "MID": 0.32,
    "FWD": 0.28,
}


# ---------------------------------------------------------------------------
# Squad Feature Engine
# ---------------------------------------------------------------------------

class SquadEngine(BaseFeatureEngine):
    """
    Computes squad strength scores for teams.

    Integrates player form and fatigue into a single team-level quality metric.
    """

    engine_name = "squad"

    def __init__(self) -> None:
        super().__init__()
        self._fatigue_engine = FatigueEngine()

    def compute(
        self,
        entity_id: int,   # team_id
        as_of_date: date,
        **kwargs,
    ) -> FeatureResult:
        with self.session() as s:
            return self._compute_squad(s, entity_id, as_of_date)

    def _compute_squad(
        self,
        session: Session,
        team_id: int,
        as_of_date: date,
    ) -> FeatureResult:
        # Fetch squad: all active players for this team with recent form data
        players = session.execute(
            text("""
                SELECT
                    p.id          AS player_id,
                    p.name,
                    p.position,
                    pf.form_index,
                    pf.minutes_played,
                    pf.as_of_date AS form_date
                FROM players p
                LEFT JOIN LATERAL (
                    SELECT form_index, minutes_played, as_of_date
                    FROM player_form
                    WHERE player_id = p.id
                      AND as_of_date <= :dt
                      AND window_matches = 5
                    ORDER BY as_of_date DESC
                    LIMIT 1
                ) pf ON TRUE
                WHERE p.team_id = :tid
                  AND p.is_active = TRUE
                ORDER BY pf.form_index DESC NULLS LAST
            """),
            {"tid": team_id, "dt": as_of_date},
        ).fetchall()

        # Fetch fatigue scores for this team
        fatigue_data = self._fatigue_engine.compute_team_average(team_id, as_of_date)

        if not players:
            return self._empty_squad_result(team_id, as_of_date, fatigue_data)

        # Classify available vs unavailable
        # Players with form data in last 60 days are considered "in squad"
        available: list[dict] = []
        missing: list[dict]   = []

        cutoff_days = 60
        for p in players:
            form_index = float(p[3]) if p[3] is not None else None
            form_date  = p[5]

            # Availability heuristic: has played recently
            is_available = (
                form_date is not None
                and (as_of_date - form_date).days <= cutoff_days
            )

            entry = {
                "player_id":  p[0],
                "name":       p[1],
                "position":   p[2] or "MID",
                "form_index": form_index if form_index is not None else 50.0,
            }

            if is_available:
                available.append(entry)
            else:
                missing.append(entry)

        n_available = len(available)
        n_missing   = len(missing)
        n_total     = n_available + n_missing

        if n_available == 0:
            return self._empty_squad_result(team_id, as_of_date, fatigue_data)

        # Average squad quality (unweighted)
        form_indices = [p["form_index"] for p in available]
        avg_quality  = float(np.mean(form_indices))

        # Position-weighted quality
        position_quality = self._position_weighted_quality(available)

        # Form-adjusted quality: penalise for fatigue
        avg_fatigue      = fatigue_data.get("team_avg_fatigue", 100.0)
        fatigue_penalty  = (100.0 - avg_fatigue) / 100.0   # 0=no penalty, 1=max penalty
        form_adj_quality = avg_quality * (1.0 - fatigue_penalty * 0.3)   # up to 30% reduction

        # Missing players penalty: losing key players hurts more
        # Penalty proportional to average quality of missing players
        missing_quality = float(np.mean([p["form_index"] for p in missing])) if missing else 0.0
        missing_penalty = (missing_quality / 100.0) * min(n_missing / 11.0, 0.5) * 20.0

        # Final squad strength score (0-100)
        raw_score = (
            0.50 * form_adj_quality
          + 0.35 * position_quality
          + 0.15 * (n_available / max(n_total, 1) * 100.0)
          - missing_penalty
        )
        squad_strength_score = float(np.clip(raw_score, 0.0, 100.0))

        features = {
            # Availability
            "available_players":    n_available,
            "missing_players":      n_missing,
            "squad_completeness":   round(n_available / max(n_total, 1), 4),

            # Quality
            "avg_squad_quality":    round(avg_quality, 2),
            "position_weighted_quality": round(position_quality, 2),
            "form_adjusted_quality":round(form_adj_quality, 2),
            "missing_player_penalty": round(missing_penalty, 2),

            # Fatigue integration
            "team_avg_fatigue":     fatigue_data.get("team_avg_fatigue", 100.0),
            "team_min_fatigue":     fatigue_data.get("team_min_fatigue", 100.0),
            "severely_fatigued":    fatigue_data.get("severely_fatigued", 0),

            # Final score
            "squad_strength_score": round(squad_strength_score, 2),
        }

        return FeatureResult(
            entity_type="team",
            entity_id=team_id,
            as_of_date=as_of_date,
            features=features,
            metadata={
                "team_id": team_id,
                "n_players_evaluated": len(players),
            },
        )

    # ------------------------------------------------------------------
    # Match-level differential features
    # ------------------------------------------------------------------

    def compute_match_features(
        self,
        home_team_id: int,
        away_team_id: int,
        as_of_date: date,
    ) -> FeatureResult:
        """
        Produce squad differential features for a specific match.
        Used by the Match Prediction Model as input features.
        """
        home = self.compute(home_team_id, as_of_date)
        away = self.compute(away_team_id, as_of_date)

        hf = home.features
        af = away.features

        features = {
            "home_squad_strength":  hf["squad_strength_score"],
            "away_squad_strength":  af["squad_strength_score"],
            "squad_strength_diff":  round(hf["squad_strength_score"] - af["squad_strength_score"], 2),

            "home_avg_quality":     hf["avg_squad_quality"],
            "away_avg_quality":     af["avg_squad_quality"],
            "avg_quality_diff":     round(hf["avg_squad_quality"] - af["avg_squad_quality"], 2),

            "home_form_adj_quality":hf["form_adjusted_quality"],
            "away_form_adj_quality":af["form_adjusted_quality"],
            "form_adj_quality_diff":round(hf["form_adjusted_quality"] - af["form_adjusted_quality"], 2),

            "home_fatigue":         hf["team_avg_fatigue"],
            "away_fatigue":         af["team_avg_fatigue"],
            "fatigue_diff":         round(hf["team_avg_fatigue"] - af["team_avg_fatigue"], 2),

            "home_missing":         hf["missing_players"],
            "away_missing":         af["missing_players"],
            "missing_diff":         af["missing_players"] - hf["missing_players"],
        }

        return FeatureResult(
            entity_type="match",
            entity_id=0,
            as_of_date=as_of_date,
            features=features,
            metadata={"home_team_id": home_team_id, "away_team_id": away_team_id},
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _position_weighted_quality(self, players: list[dict]) -> float:
        """
        Weight player quality scores by position group.
        Falls back to unweighted mean if position data is incomplete.
        """
        group_scores: dict[str, list[float]] = {g: [] for g in POSITION_GROUPS}

        for p in players:
            pos = (p.get("position") or "MID").upper()
            assigned = False
            for group, aliases in POSITION_GROUPS.items():
                if any(alias.upper() in pos for alias in aliases):
                    group_scores[group].append(p["form_index"])
                    assigned = True
                    break
            if not assigned:
                group_scores["MID"].append(p["form_index"])

        total_weight = 0.0
        weighted_sum = 0.0
        for group, scores in group_scores.items():
            if scores:
                group_avg    = float(np.mean(scores))
                weight       = POSITION_WEIGHTS[group]
                weighted_sum += weight * group_avg
                total_weight += weight

        if total_weight == 0:
            return float(np.mean([p["form_index"] for p in players]))

        return weighted_sum / total_weight

    def _empty_squad_result(
        self,
        team_id: int,
        as_of_date: date,
        fatigue_data: dict,
    ) -> FeatureResult:
        return FeatureResult(
            entity_type="team",
            entity_id=team_id,
            as_of_date=as_of_date,
            features={
                "available_players": 0, "missing_players": 0,
                "squad_completeness": 0.0,
                "avg_squad_quality": 50.0,
                "position_weighted_quality": 50.0,
                "form_adjusted_quality": 50.0,
                "missing_player_penalty": 0.0,
                "team_avg_fatigue": fatigue_data.get("team_avg_fatigue", 100.0),
                "team_min_fatigue": fatigue_data.get("team_min_fatigue", 100.0),
                "severely_fatigued": fatigue_data.get("severely_fatigued", 0),
                "squad_strength_score": 50.0,
            },
            metadata={"team_id": team_id},
        )

    # ------------------------------------------------------------------
    # Bulk compute
    # ------------------------------------------------------------------

    def compute_all(self, as_of_date: date, **kwargs) -> list[FeatureResult]:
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
                self.logger.warning("Squad features failed for team=%d: %s", team_id, e)

        return results

    def write_to_db(self, session: Session, result: FeatureResult) -> None:
        f = result.features
        session.execute(
            text("""
                INSERT INTO squad_availability (
                    team_id, as_of_date,
                    available_players, missing_players,
                    avg_squad_quality, form_adjusted_quality,
                    squad_strength_score
                ) VALUES (
                    :tid, :dt,
                    :ap, :mp,
                    :aq, :faq,
                    :ss
                )
                ON CONFLICT (team_id, as_of_date) DO UPDATE SET
                    available_players    = EXCLUDED.available_players,
                    missing_players      = EXCLUDED.missing_players,
                    avg_squad_quality    = EXCLUDED.avg_squad_quality,
                    form_adjusted_quality = EXCLUDED.form_adjusted_quality,
                    squad_strength_score = EXCLUDED.squad_strength_score,
                    updated_at           = NOW()
            """),
            {
                "tid": result.entity_id,
                "dt":  result.as_of_date,
                "ap":  f["available_players"],
                "mp":  f["missing_players"],
                "aq":  f["avg_squad_quality"],
                "faq": f["form_adjusted_quality"],
                "ss":  f["squad_strength_score"],
            },
        )
