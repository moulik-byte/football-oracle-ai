"""
Football Oracle AI — Form Feature Engine
Module 3: Feature Engineering

Computes rolling form metrics for teams and players.

Team Form (last N matches):
  - Wins / Draws / Losses
  - Goals scored / conceded
  - xG for / against
  - Possession average
  - Weighted Form Score (0-100): recent matches weighted more heavily

Player Form (last N matches):
  - Goals, Assists, xG, xA
  - Minutes played
  - Progressive carries / passes
  - Player Form Index (0-100): normalised composite score

Both engines write their results back to team_form and player_form tables.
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
    ewm_mean,
    get_logger,
    to_index_100,
)

logger = get_logger("form")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TEAM_FORM_WINDOWS   = [5, 10]       # compute form over last 5 and last 10 matches
PLAYER_FORM_WINDOW  = 5             # rolling window for player form index

# Weights for Team Form Score composite
FORM_SCORE_WEIGHTS = {
    "win_rate":         0.35,
    "goal_diff_rate":   0.25,
    "xg_diff_rate":     0.25,
    "possession_rate":  0.15,
}

# Player Form Index component weights
PLAYER_FORM_WEIGHTS = {
    "goal_contribution_rate": 0.30,   # (goals + assists) / 90
    "xg_rate":                0.25,   # xG per 90
    "xa_rate":                0.15,   # xA per 90
    "progressive_rate":       0.20,   # (carries + passes) / 90
    "minutes_share":          0.10,   # minutes / 90 (availability)
}

# Normalisation bounds for player stats per 90
PLAYER_BOUNDS = {
    "goal_contribution_rate": (0.0, 1.5),
    "xg_rate":                (0.0, 1.2),
    "xa_rate":                (0.0, 0.8),
    "progressive_rate":       (0.0, 15.0),
    "minutes_share":          (0.0, 1.0),
}


# ---------------------------------------------------------------------------
# Team Form Engine
# ---------------------------------------------------------------------------

class TeamFormEngine(BaseFeatureEngine):
    """
    Computes rolling form features for international teams.
    Reads from the matches table and events table (for xG/possession).
    Writes results to team_form.
    """

    engine_name = "team_form"

    def compute(
        self,
        entity_id: int,
        as_of_date: date,
        window: int = 5,
        **kwargs,
    ) -> FeatureResult:
        """Compute form features for one team over a rolling window."""
        with self.session() as s:
            return self._compute_team_form(s, entity_id, as_of_date, window)

    def _compute_team_form(
        self,
        session: Session,
        team_id: int,
        as_of_date: date,
        window: int,
    ) -> FeatureResult:

        # Fetch last N completed matches for this team
        rows = session.execute(
            text("""
                SELECT
                    m.id,
                    m.match_date,
                    m.home_team_id,
                    m.away_team_id,
                    m.home_score,
                    m.away_score,
                    m.neutral_venue,
                    e.xg_total,
                    e.xga_total,
                    e.possession_pct
                FROM matches m
                LEFT JOIN events e ON e.match_id = m.id AND e.team_id = :tid
                WHERE (m.home_team_id = :tid OR m.away_team_id = :tid)
                  AND m.status = 'completed'
                  AND m.match_date <= :dt
                  AND m.home_score IS NOT NULL
                ORDER BY m.match_date DESC, m.id DESC
                LIMIT :w
            """),
            {"tid": team_id, "dt": as_of_date, "w": window},
        ).fetchall()

        if not rows:
            return self._empty_form_result(team_id, as_of_date, window)

        # Accumulate stats
        wins = draws = losses = 0
        goals_for = goals_against = 0
        xg_for_list: list[float]  = []
        xg_against_list: list[float] = []
        possession_list: list[float] = []
        recency_weights: list[float] = []

        for i, row in enumerate(rows):
            is_home = row[2] == team_id
            gf = row[4] if is_home else row[5]
            ga = row[5] if is_home else row[4]

            if gf is None or ga is None:
                continue

            if gf > ga:
                wins += 1
            elif gf == ga:
                draws += 1
            else:
                losses += 1

            goals_for     += gf
            goals_against += ga

            if row[7] is not None:
                xg_for_list.append(float(row[7]))
            if row[8] is not None:
                xg_against_list.append(float(row[8]))
            if row[9] is not None:
                possession_list.append(float(row[9]))

            # Exponential recency weight (most recent = highest)
            recency_weights.append(np.exp(-0.2 * i))

        n = wins + draws + losses
        if n == 0:
            return self._empty_form_result(team_id, as_of_date, window)

        # Core rates
        win_rate       = wins / n
        goal_diff      = goals_for - goals_against
        goal_diff_rate = np.tanh(goal_diff / (n * 2))     # bounded [-1, 1]

        xg_diff        = (np.mean(xg_for_list) - np.mean(xg_against_list)) if xg_for_list else 0.0
        xg_diff_rate   = np.tanh(xg_diff)

        possession_rate = (np.mean(possession_list) - 50.0) / 50.0 if possession_list else 0.0

        # Composite weighted form score → 0-100
        raw_score = (
            FORM_SCORE_WEIGHTS["win_rate"]       * win_rate
          + FORM_SCORE_WEIGHTS["goal_diff_rate"] * ((goal_diff_rate + 1) / 2)
          + FORM_SCORE_WEIGHTS["xg_diff_rate"]   * ((xg_diff_rate + 1) / 2)
          + FORM_SCORE_WEIGHTS["possession_rate"]* ((possession_rate + 1) / 2)
        )
        form_score = round(raw_score * 100.0, 2)

        features = {
            # Counts
            "wins":              wins,
            "draws":             draws,
            "losses":            losses,
            "goals_scored":      goals_for,
            "goals_conceded":    goals_against,
            "goal_difference":   goal_diff,
            "matches_played":    n,

            # Rates
            "win_rate":          round(win_rate, 4),
            "goals_per_game":    round(goals_for / n, 4),
            "conceded_per_game": round(goals_against / n, 4),
            "goal_diff_per_game":round(goal_diff / n, 4),

            # xG
            "xg_for_avg":        round(float(np.mean(xg_for_list)), 4) if xg_for_list else None,
            "xg_against_avg":    round(float(np.mean(xg_against_list)), 4) if xg_against_list else None,
            "xg_diff_avg":       round(xg_diff, 4),

            # Possession
            "possession_avg":    round(float(np.mean(possession_list)), 2) if possession_list else None,

            # Composite
            "form_score":        form_score,
            "window_matches":    window,
        }

        return FeatureResult(
            entity_type="team",
            entity_id=team_id,
            as_of_date=as_of_date,
            features=features,
            metadata={"window": window, "n_matches": n},
        )

    def _empty_form_result(self, team_id: int, as_of_date: date, window: int) -> FeatureResult:
        return FeatureResult(
            entity_type="team",
            entity_id=team_id,
            as_of_date=as_of_date,
            features={
                "wins": 0, "draws": 0, "losses": 0,
                "goals_scored": 0, "goals_conceded": 0,
                "goal_difference": 0, "matches_played": 0,
                "win_rate": 0.0, "goals_per_game": 0.0,
                "conceded_per_game": 0.0, "goal_diff_per_game": 0.0,
                "xg_for_avg": None, "xg_against_avg": None, "xg_diff_avg": 0.0,
                "possession_avg": None, "form_score": 50.0,
                "window_matches": window,
            },
            metadata={"window": window, "n_matches": 0},
        )

    def compute_all(self, as_of_date: date, **kwargs) -> list[FeatureResult]:
        """Compute and persist form for all active teams across all windows."""
        with self.session() as s:
            team_ids = [
                r[0] for r in s.execute(
                    text("SELECT id FROM teams WHERE is_active = TRUE ORDER BY id")
                ).fetchall()
            ]

        results = []
        for team_id in team_ids:
            for window in TEAM_FORM_WINDOWS:
                try:
                    result = self.compute(team_id, as_of_date, window=window)
                    with self.session() as s:
                        self.write_to_db(s, result)
                    results.append(result)
                except Exception as e:
                    self.logger.warning(
                        "Team form failed for team=%d window=%d: %s", team_id, window, e
                    )
        return results

    def write_to_db(self, session: Session, result: FeatureResult) -> None:
        f = result.features
        session.execute(
            text("""
                INSERT INTO team_form (
                    team_id, as_of_date, window_matches,
                    wins, draws, losses,
                    goals_scored, goals_conceded,
                    xg_for, xg_against, possession_avg,
                    form_score
                ) VALUES (
                    :tid, :dt, :wm,
                    :w, :d, :l,
                    :gs, :gc,
                    :xgf, :xga, :poss,
                    :fs
                )
                ON CONFLICT (team_id, as_of_date, window_matches) DO UPDATE SET
                    wins           = EXCLUDED.wins,
                    draws          = EXCLUDED.draws,
                    losses         = EXCLUDED.losses,
                    goals_scored   = EXCLUDED.goals_scored,
                    goals_conceded = EXCLUDED.goals_conceded,
                    xg_for         = EXCLUDED.xg_for,
                    xg_against     = EXCLUDED.xg_against,
                    possession_avg = EXCLUDED.possession_avg,
                    form_score     = EXCLUDED.form_score,
                    updated_at     = NOW()
            """),
            {
                "tid": result.entity_id, "dt": result.as_of_date,
                "wm":  f["window_matches"],
                "w":   f["wins"], "d": f["draws"], "l": f["losses"],
                "gs":  f["goals_scored"], "gc": f["goals_conceded"],
                "xgf": f.get("xg_for_avg"), "xga": f.get("xg_against_avg"),
                "poss":f.get("possession_avg"), "fs": float(f["form_score"]) if f["form_score"] is not None else None,
            },
        )


# ---------------------------------------------------------------------------
# Player Form Engine
# ---------------------------------------------------------------------------

class PlayerFormEngine(BaseFeatureEngine):
    """
    Computes rolling Player Form Index (0-100) from raw per-match stats.
    Reads from player_form (window=1 rows written by FBref loader).
    Writes rolling aggregates back to player_form (window=5).
    """

    engine_name = "player_form"

    def compute(
        self,
        entity_id: int,
        as_of_date: date,
        window: int = PLAYER_FORM_WINDOW,
        **kwargs,
    ) -> FeatureResult:
        with self.session() as s:
            return self._compute_player_form(s, entity_id, as_of_date, window)

    def _compute_player_form(
        self,
        session: Session,
        player_id: int,
        as_of_date: date,
        window: int,
    ) -> FeatureResult:
        # Fetch last N single-match form rows
        rows = session.execute(
            text("""
                SELECT
                    goals, assists, xg, xa, minutes_played,
                    progressive_carries, progressive_passes,
                    shots_total, key_passes, as_of_date,
                    team_id
                FROM player_form
                WHERE player_id = :pid
                  AND as_of_date <= :dt
                  AND window_matches = 1
                ORDER BY as_of_date DESC
                LIMIT :w
            """),
            {"pid": player_id, "dt": as_of_date, "w": window},
        ).fetchall()

        if not rows:
            return self._empty_player_form(player_id, as_of_date, window)

        team_id = rows[0][10]

        # Aggregate
        total_goals  = sum(int(r[0] or 0) for r in rows)
        total_assists = sum(int(r[1] or 0) for r in rows)
        total_xg     = sum(float(r[2] or 0) for r in rows)
        total_xa     = sum(float(r[3] or 0) for r in rows)
        total_mins   = sum(int(r[4] or 0) for r in rows)
        total_pc     = sum(int(r[5] or 0) for r in rows)
        total_pp     = sum(int(r[6] or 0) for r in rows)
        total_shots  = sum(int(r[7] or 0) for r in rows)
        total_kp     = sum(int(r[8] or 0) for r in rows)
        n            = len(rows)

        # Per-90 rates
        mins_90 = max(total_mins / 90.0, 0.01)

        gc_rate   = (total_goals + total_assists) / mins_90
        xg_rate   = total_xg / mins_90
        xa_rate   = total_xa / mins_90
        prog_rate = (total_pc + total_pp) / mins_90
        mins_share = min(total_mins / (n * 90.0), 1.0)   # fraction of available mins

        # Normalise each component to [0, 1] using known bounds
        def norm(val: float, key: str) -> float:
            lo, hi = PLAYER_BOUNDS[key]
            if hi == lo:
                return 0.0
            return float(np.clip((val - lo) / (hi - lo), 0.0, 1.0))

        components = {
            "goal_contribution_rate": norm(gc_rate,   "goal_contribution_rate"),
            "xg_rate":                norm(xg_rate,   "xg_rate"),
            "xa_rate":                norm(xa_rate,   "xa_rate"),
            "progressive_rate":       norm(prog_rate, "progressive_rate"),
            "minutes_share":          norm(mins_share,"minutes_share"),
        }

        # Weighted composite → 0-100
        raw_index = sum(
            PLAYER_FORM_WEIGHTS[k] * v
            for k, v in components.items()
        )
        form_index = round(raw_index * 100.0, 2)

        features = {
            # Totals
            "goals":               total_goals,
            "assists":             total_assists,
            "xg":                  round(total_xg, 3),
            "xa":                  round(total_xa, 3),
            "minutes_played":      total_mins,
            "progressive_carries": total_pc,
            "progressive_passes":  total_pp,
            "shots_total":         total_shots,
            "key_passes":          total_kp,
            "matches_in_window":   n,

            # Per-90 rates
            "goal_contribution_per90": round(gc_rate, 4),
            "xg_per90":                round(xg_rate, 4),
            "xa_per90":                round(xa_rate, 4),
            "progressive_per90":       round(prog_rate, 4),
            "minutes_share":           round(mins_share, 4),

            # Normalised components
            **{f"norm_{k}": round(v, 4) for k, v in components.items()},

            # Final index
            "form_index":          form_index,
            "window_matches":      window,
        }

        return FeatureResult(
            entity_type="player",
            entity_id=player_id,
            as_of_date=as_of_date,
            features=features,
            metadata={"window": window, "team_id": team_id, "n_matches": n},
        )

    def _empty_player_form(
        self, player_id: int, as_of_date: date, window: int
    ) -> FeatureResult:
        return FeatureResult(
            entity_type="player",
            entity_id=player_id,
            as_of_date=as_of_date,
            features={
                "goals": 0, "assists": 0, "xg": 0.0, "xa": 0.0,
                "minutes_played": 0, "progressive_carries": 0,
                "progressive_passes": 0, "shots_total": 0,
                "key_passes": 0, "matches_in_window": 0,
                "goal_contribution_per90": 0.0, "xg_per90": 0.0,
                "xa_per90": 0.0, "progressive_per90": 0.0,
                "minutes_share": 0.0, "form_index": 0.0,
                "window_matches": window,
            },
            metadata={"window": window, "n_matches": 0},
        )

    def compute_all(self, as_of_date: date, **kwargs) -> list[FeatureResult]:
        """Compute form for all active players who have data in the window."""
        with self.session() as s:
            player_ids = [
                r[0] for r in s.execute(
                    text("""
                        SELECT DISTINCT player_id
                        FROM player_form
                        WHERE as_of_date <= :dt
                          AND window_matches = 1
                        ORDER BY player_id
                    """),
                    {"dt": as_of_date},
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
                self.logger.warning("Player form failed for player=%d: %s", player_id, e)

        return results

    def write_to_db(self, session: Session, result: FeatureResult) -> None:
        f = result.features
        team_id = result.metadata.get("team_id")

        session.execute(
            text("""
                INSERT INTO player_form (
                    player_id, team_id, as_of_date, window_matches,
                    goals, assists, xg, xa, minutes_played,
                    progressive_carries, progressive_passes,
                    shots_total, key_passes,
                    form_index, source_name
                ) VALUES (
                    :pid, :tid, :dt, :wm,
                    :g, :a, :xg, :xa, :mp,
                    :pc, :pp,
                    :st, :kp,
                    :fi, 'derived'
                )
                ON CONFLICT (player_id, as_of_date, window_matches) DO UPDATE SET
                    goals               = EXCLUDED.goals,
                    assists             = EXCLUDED.assists,
                    xg                  = EXCLUDED.xg,
                    xa                  = EXCLUDED.xa,
                    minutes_played      = EXCLUDED.minutes_played,
                    progressive_carries = EXCLUDED.progressive_carries,
                    progressive_passes  = EXCLUDED.progressive_passes,
                    shots_total         = EXCLUDED.shots_total,
                    key_passes          = EXCLUDED.key_passes,
                    form_index          = EXCLUDED.form_index,
                    updated_at          = NOW()
            """),
            {
                "pid": result.entity_id,
                "tid": team_id,
                "dt":  result.as_of_date,
                "wm":  f["window_matches"],
                "g":   f["goals"], "a": f["assists"],
                "xg":  f["xg"], "xa": f["xa"],
                "mp":  f["minutes_played"],
                "pc":  f["progressive_carries"], "pp": f["progressive_passes"],
                "st":  f["shots_total"], "kp": f["key_passes"],
                "fi":  f["form_index"],
            },
        )
