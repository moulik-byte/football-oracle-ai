"""
Football Oracle AI — Fatigue Feature Engine
Module 3: Feature Engineering

Computes per-player fatigue scores from match load data.

Inputs (from matches + player_form):
  - Minutes played in last 7 days
  - Minutes played in last 14 days
  - Consecutive starts
  - Days since last match (recovery)

Output:
  - Fatigue Score (0-100): 0 = exhausted, 100 = fully rested
  - Fatigue Index components (for SHAP explainability)
  - Team-level average fatigue (for Squad Strength Engine)

The fatigue formula uses a composite of:
  1. Short-term load (7-day minutes) — captures acute fatigue
  2. Medium-term load (14-day minutes) — captures accumulated fatigue
  3. Consecutive starts penalty — exponential cost of back-to-back games
  4. Recovery bonus — time since last appearance
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from features.base import (
    BaseFeatureEngine,
    FeatureResult,
    get_logger,
    minmax_scale,
    to_index_100,
)

logger = get_logger("fatigue")

# ---------------------------------------------------------------------------
# Fatigue model constants
# ---------------------------------------------------------------------------

# Maximum expected workload thresholds
MAX_MINS_7D     = 180.0    # two full matches in 7 days
MAX_MINS_14D    = 360.0    # four full matches in 14 days
MAX_CONS_STARTS = 10       # beyond this = extreme workload
MAX_RECOVERY    = 14       # 14 days rest = fully recovered
MATCH_MINS      = 90       # standard match duration

# Component weights in fatigue composite
FATIGUE_WEIGHTS = {
    "acute_load":      0.35,   # 7-day minutes
    "chronic_load":    0.25,   # 14-day minutes
    "consecutive":     0.25,   # consecutive starts penalty
    "recovery":        0.15,   # days since last match
}


# ---------------------------------------------------------------------------
# Fatigue Feature Engine
# ---------------------------------------------------------------------------

class FatigueEngine(BaseFeatureEngine):
    """
    Computes player fatigue scores as of a given date.

    Fatigue Score interpretation:
      90-100  Fully rested — optimal condition
      70-89   Light fatigue — minor performance impact
      50-69   Moderate fatigue — noticeable impact expected
      30-49   High fatigue — substitution risk, reduced effectiveness
      0-29    Severe fatigue — unlikely to start / injury risk elevated

    Usage:
        engine = FatigueEngine()
        result = engine.compute(player_id=42, as_of_date=date(2022, 11, 20))
        results = engine.compute_all(as_of_date=date.today())
    """

    engine_name = "fatigue"

    def compute(
        self,
        entity_id: int,
        as_of_date: date,
        **kwargs,
    ) -> FeatureResult:
        with self.session() as s:
            return self._compute_player_fatigue(s, entity_id, as_of_date)

    def _compute_player_fatigue(
        self,
        session: Session,
        player_id: int,
        as_of_date: date,
    ) -> FeatureResult:
        # Fetch recent match appearances for this player
        rows = session.execute(
            text("""
                SELECT
                    pf.as_of_date,
                    pf.minutes_played,
                    pf.team_id
                FROM player_form pf
                WHERE pf.player_id = :pid
                  AND pf.as_of_date <= :dt
                  AND pf.window_matches = 1
                  AND pf.minutes_played > 0
                ORDER BY pf.as_of_date DESC
                LIMIT 15
            """),
            {"pid": player_id, "dt": as_of_date},
        ).fetchall()

        if not rows:
            # No data — assume rested
            return self._rested_result(player_id, as_of_date)

        team_id = rows[0][2]

        # Days since last match
        last_match_date = rows[0][0]
        recovery_days = (as_of_date - last_match_date).days

        # Minutes in last 7 and 14 days
        cutoff_7d  = as_of_date - timedelta(days=7)
        cutoff_14d = as_of_date - timedelta(days=14)

        mins_7d  = sum(int(r[1] or 0) for r in rows if r[0] >= cutoff_7d)
        mins_14d = sum(int(r[1] or 0) for r in rows if r[0] >= cutoff_14d)

        # Consecutive starts (most recent streak of appearances)
        consecutive_starts = self._count_consecutive_starts(rows, as_of_date)

        # ---------------------------------------------------------------
        # Fatigue components (each 0-1, where 1 = most fatigued)
        # ---------------------------------------------------------------

        # Acute load: fraction of max 7-day workload
        acute_load = min(mins_7d / MAX_MINS_7D, 1.0)

        # Chronic load: fraction of max 14-day workload
        chronic_load = min(mins_14d / MAX_MINS_14D, 1.0)

        # Consecutive starts penalty: exponential curve
        # 0 starts=0, 3 starts=0.37, 6 starts=0.70, 10 starts=0.93
        consecutive_fatigue = 1.0 - np.exp(-0.25 * consecutive_starts)

        # Recovery: inverse — more days = less fatigue
        # 0 days=1.0 (no rest), 7 days=0.5, 14+ days=0.0
        recovery_fatigue = max(0.0, 1.0 - (recovery_days / MAX_RECOVERY))

        # Weighted composite fatigue (0 = fresh, 1 = exhausted)
        composite_fatigue = (
            FATIGUE_WEIGHTS["acute_load"]   * acute_load
          + FATIGUE_WEIGHTS["chronic_load"] * chronic_load
          + FATIGUE_WEIGHTS["consecutive"]  * float(consecutive_fatigue)
          + FATIGUE_WEIGHTS["recovery"]     * recovery_fatigue
        )

        # Convert to fatigue score: 100 = fully rested, 0 = exhausted
        fatigue_score = round((1.0 - composite_fatigue) * 100.0, 2)
        fatigue_score = float(np.clip(fatigue_score, 0.0, 100.0))

        # Fatigue tier (for natural language explanation)
        tier = self._fatigue_tier(fatigue_score)

        features = {
            # Raw inputs
            "minutes_last_7d":      mins_7d,
            "minutes_last_14d":     mins_14d,
            "consecutive_starts":   consecutive_starts,
            "recovery_days":        recovery_days,

            # Components (0-1, higher = more fatigued)
            "acute_load":           round(float(acute_load), 4),
            "chronic_load":         round(float(chronic_load), 4),
            "consecutive_fatigue":  round(float(consecutive_fatigue), 4),
            "recovery_fatigue":     round(float(recovery_fatigue), 4),
            "composite_fatigue":    round(float(composite_fatigue), 4),

            # Final output (0-100, higher = fresher)
            "fatigue_score":        fatigue_score,
            "fatigue_tier":         tier,

            # Contextual
            "last_match_date":      str(last_match_date),
            "appearances_in_window": len(rows),
        }

        return FeatureResult(
            entity_type="player",
            entity_id=player_id,
            as_of_date=as_of_date,
            features=features,
            metadata={"team_id": team_id},
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _count_consecutive_starts(
        rows: list,
        as_of_date: date,
    ) -> int:
        """
        Count consecutive match appearances looking backward from as_of_date.
        A gap of more than 10 days resets the streak (tournament break / injury).
        """
        streak = 0
        prev_date: date | None = None

        for row in rows:
            match_date = row[0]
            mins = int(row[1] or 0)

            if mins == 0:
                break   # didn't play — streak ends

            if prev_date is not None:
                gap = (prev_date - match_date).days
                if gap > 10:
                    break   # gap too large — new campaign

            streak += 1
            prev_date = match_date

        return streak

    @staticmethod
    def _fatigue_tier(score: float) -> str:
        if score >= 90:
            return "fully_rested"
        elif score >= 70:
            return "light_fatigue"
        elif score >= 50:
            return "moderate_fatigue"
        elif score >= 30:
            return "high_fatigue"
        else:
            return "severe_fatigue"

    def _rested_result(self, player_id: int, as_of_date: date) -> FeatureResult:
        return FeatureResult(
            entity_type="player",
            entity_id=player_id,
            as_of_date=as_of_date,
            features={
                "minutes_last_7d": 0,
                "minutes_last_14d": 0,
                "consecutive_starts": 0,
                "recovery_days": 99,
                "acute_load": 0.0,
                "chronic_load": 0.0,
                "consecutive_fatigue": 0.0,
                "recovery_fatigue": 0.0,
                "composite_fatigue": 0.0,
                "fatigue_score": 100.0,
                "fatigue_tier": "fully_rested",
                "last_match_date": None,
                "appearances_in_window": 0,
            },
            metadata={},
        )

    # ------------------------------------------------------------------
    # Bulk compute
    # ------------------------------------------------------------------

    def compute_all(self, as_of_date: date, **kwargs) -> list[FeatureResult]:
        """Compute fatigue for all players with recent activity."""
        window = timedelta(days=21)
        cutoff = as_of_date - window

        with self.session() as s:
            player_ids = [
                r[0] for r in s.execute(
                    text("""
                        SELECT DISTINCT player_id
                        FROM player_form
                        WHERE as_of_date >= :cutoff
                          AND as_of_date <= :dt
                          AND window_matches = 1
                          AND minutes_played > 0
                        ORDER BY player_id
                    """),
                    {"cutoff": cutoff, "dt": as_of_date},
                ).fetchall()
            ]

        results = []
        for player_id in player_ids:
            try:
                result = self.compute(player_id, as_of_date)
                with self.session() as s:
                    self.write_to_db(s, result)
                results.append(result)
            except Exception as e:
                self.logger.warning("Fatigue failed for player=%d: %s", player_id, e)

        return results

    def compute_team_average(
        self,
        team_id: int,
        as_of_date: date,
        min_players: int = 11,
    ) -> dict[str, Any]:
        """
        Compute average fatigue metrics for a team's active squad.
        Used by SquadEngine as a team-level feature.
        """
        with self.session() as s:
            player_ids = [
                r[0] for r in s.execute(
                    text("""
                        SELECT DISTINCT pf.player_id
                        FROM player_form pf
                        JOIN players p ON p.id = pf.player_id
                        WHERE p.team_id = :tid
                          AND pf.as_of_date <= :dt
                          AND pf.window_matches = 1
                        ORDER BY pf.player_id
                        LIMIT 25
                    """),
                    {"tid": team_id, "dt": as_of_date},
                ).fetchall()
            ]

        scores = []
        for pid in player_ids:
            try:
                result = self.compute(pid, as_of_date)
                scores.append(result.features["fatigue_score"])
            except Exception:
                pass

        if not scores:
            return {"team_avg_fatigue": 100.0, "team_min_fatigue": 100.0, "n_players": 0}

        return {
            "team_avg_fatigue": round(float(np.mean(scores)), 2),
            "team_min_fatigue": round(float(np.min(scores)), 2),
            "team_max_fatigue": round(float(np.max(scores)), 2),
            "team_fatigue_std": round(float(np.std(scores)), 2),
            "n_players": len(scores),
            "severely_fatigued": sum(1 for s in scores if s < 30),
        }

    def write_to_db(self, session: Session, result: FeatureResult) -> None:
        f = result.features
        team_id = result.metadata.get("team_id")

        session.execute(
            text("""
                INSERT INTO fatigue (
                    player_id, team_id, as_of_date,
                    minutes_last_7d, minutes_last_14d,
                    consecutive_starts, recovery_days,
                    fatigue_score
                ) VALUES (
                    :pid, :tid, :dt,
                    :m7, :m14,
                    :cs, :rd,
                    :fs
                )
                ON CONFLICT (player_id, as_of_date) DO UPDATE SET
                    minutes_last_7d    = EXCLUDED.minutes_last_7d,
                    minutes_last_14d   = EXCLUDED.minutes_last_14d,
                    consecutive_starts = EXCLUDED.consecutive_starts,
                    recovery_days      = EXCLUDED.recovery_days,
                    fatigue_score      = EXCLUDED.fatigue_score,
                    updated_at         = NOW()
            """),
            {
                "pid": result.entity_id,
                "tid": team_id,
                "dt":  result.as_of_date,
                "m7":  f["minutes_last_7d"],
                "m14": f["minutes_last_14d"],
                "cs":  f["consecutive_starts"],
                "rd":  f["recovery_days"],
                "fs":  f["fatigue_score"],
            },
        )
