"""
Football Oracle AI — xG Feature Engine
Module 3: Feature Engineering

Prepares shot-level features for the Expected Goals (xG) Model.

Input: shots table (populated by StatsBombLoader)
Output:
  - Training dataset: feature matrix X + target y (is_goal)
  - Inference features: per-shot feature dict for live prediction
  - Team-level xG aggregates: written back to events table

Features extracted per shot:
  - Distance to goal (metres)
  - Angle subtended by goal posts (degrees)
  - Body part (one-hot: head, right_foot, left_foot, other)
  - Shot type (one-hot: open_play, free_kick, corner, penalty)
  - Play pattern (one-hot: regular_play, from_corner, etc.)
  - Match state at time of shot (goal difference)
  - Minute of match (binned + raw)
  - Is penalty (binary shortcut — penalties have fixed xG ≈ 0.76)

The xG model itself lives in models/xg/ (Module 4).
This engine only prepares the feature matrix.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from features.base import (
    BaseFeatureEngine,
    FeatureResult,
    get_logger,
    minmax_scale,
)

logger = get_logger("xg")

# ---------------------------------------------------------------------------
# Feature schema — defines the exact column order for the xG model
# ---------------------------------------------------------------------------

# Numeric features (continuous)
XG_NUMERIC_FEATURES = [
    "distance_m",
    "angle_deg",
    "minute",
    "score_state",
    "is_first_half",          # derived: minute <= 45
]

# Categorical features (one-hot encoded)
XG_BODY_PART_COLS   = ["body_right_foot", "body_left_foot", "body_head", "body_other"]
XG_SHOT_TYPE_COLS   = ["type_open_play", "type_free_kick", "type_corner", "type_penalty"]
XG_PLAY_PATTERN_COLS = [
    "pattern_regular_play", "pattern_from_corner", "pattern_from_free_kick",
    "pattern_from_throw_in", "pattern_from_keeper", "pattern_from_goal_kick",
    "pattern_from_counter", "pattern_other",
]

# Full ordered feature list (must match xG model training order)
XG_ALL_FEATURES = (
    XG_NUMERIC_FEATURES
    + XG_BODY_PART_COLS
    + XG_SHOT_TYPE_COLS
    + XG_PLAY_PATTERN_COLS
    + ["is_penalty"]   # shortcut flag
)

# Fixed xG for penalties (used as prior / fallback)
PENALTY_XG = 0.76


# ---------------------------------------------------------------------------
# xG Feature Engine
# ---------------------------------------------------------------------------

class XGFeatureEngine(BaseFeatureEngine):
    """
    Extracts shot-level features for xG model training and inference.

    Training mode:
        df = engine.build_training_dataframe()
        X = df[XG_ALL_FEATURES].values
        y = df["is_goal"].values

    Inference mode (single shot):
        features = engine.compute(shot_id, as_of_date=date.today())
        xg_prob  = model.predict_proba(features.to_vector(XG_ALL_FEATURES))

    Aggregate mode:
        engine.compute_team_xg_aggregates(match_id)  # updates events table
    """

    engine_name = "xg"

    def compute(
        self,
        entity_id: int,   # shot_id
        as_of_date: date,
        **kwargs,
    ) -> FeatureResult:
        """Extract features for a single shot."""
        with self.session() as s:
            row = s.execute(
                text("""
                    SELECT
                        id, match_id, team_id, player_id,
                        distance_m, angle_deg,
                        body_part, shot_type, play_pattern,
                        minute, score_state, is_goal
                    FROM shots
                    WHERE id = :sid
                """),
                {"sid": entity_id},
            ).fetchone()

            if row is None:
                raise ValueError(f"Shot {entity_id} not found")

        record = {
            "shot_id":      row[0],
            "match_id":     row[1],
            "team_id":      row[2],
            "player_id":    row[3],
            "distance_m":   row[4],
            "angle_deg":    row[5],
            "body_part":    row[6],
            "shot_type":    row[7],
            "play_pattern": row[8],
            "minute":       row[9],
            "score_state":  row[10],
            "is_goal":      row[11],
        }

        features = self._extract_shot_features(record)

        return FeatureResult(
            entity_type="shot",
            entity_id=entity_id,
            as_of_date=as_of_date,
            features=features,
            metadata={"match_id": row[1], "team_id": row[2]},
        )

    def _extract_shot_features(self, record: dict[str, Any]) -> dict[str, Any]:
        """Extract and encode features from a single shot record."""
        distance   = float(record.get("distance_m") or 16.0)   # default = 16m (avg)
        angle      = float(record.get("angle_deg")  or 20.0)
        minute     = int(record.get("minute")        or 45)
        score_state= int(record.get("score_state")   or 0)
        body_part  = str(record.get("body_part")     or "right_foot")
        shot_type  = str(record.get("shot_type")     or "open_play")
        play_pattern = str(record.get("play_pattern") or "regular_play")
        is_goal    = bool(record.get("is_goal", False))
        is_penalty = shot_type == "penalty"

        # One-hot: body part
        body_enc = {
            "body_right_foot": int(body_part == "right_foot"),
            "body_left_foot":  int(body_part == "left_foot"),
            "body_head":       int(body_part == "head"),
            "body_other":      int(body_part == "other"),
        }

        # One-hot: shot type
        type_enc = {
            "type_open_play":  int(shot_type == "open_play"),
            "type_free_kick":  int(shot_type == "free_kick"),
            "type_corner":     int(shot_type == "corner"),
            "type_penalty":    int(is_penalty),
        }

        # One-hot: play pattern
        pat_enc = {
            "pattern_regular_play":    int(play_pattern == "regular_play"),
            "pattern_from_corner":     int(play_pattern == "from_corner"),
            "pattern_from_free_kick":  int(play_pattern == "from_free_kick"),
            "pattern_from_throw_in":   int(play_pattern == "from_throw_in"),
            "pattern_from_keeper":     int(play_pattern == "from_keeper"),
            "pattern_from_goal_kick":  int(play_pattern == "from_goal_kick"),
            "pattern_from_counter":    int(play_pattern == "from_counter"),
            "pattern_other":           int(play_pattern == "other"),
        }

        return {
            # Numeric
            "distance_m":    round(distance, 2),
            "angle_deg":     round(angle, 2),
            "minute":        minute,
            "score_state":   score_state,
            "is_first_half": int(minute <= 45),

            # Encoded categoricals
            **body_enc,
            **type_enc,
            **pat_enc,

            # Shortcut
            "is_penalty": int(is_penalty),

            # Target (for training — not used in inference)
            "is_goal": int(is_goal),
        }

    # ------------------------------------------------------------------
    # Training dataset
    # ------------------------------------------------------------------

    def build_training_dataframe(
        self,
        source_name: str = "statsbomb",
        min_rows: int = 1000,
    ) -> pd.DataFrame:
        """
        Build a complete training DataFrame from all shots in the DB.

        Returns a DataFrame with columns = XG_ALL_FEATURES + ['is_goal'].
        Ready for direct use with XGBoost/LightGBM.
        """
        self.logger.info("Building xG training dataset from shots table")

        with self.session() as s:
            rows = s.execute(
                text("""
                    SELECT
                        id, match_id, team_id, player_id,
                        distance_m, angle_deg,
                        body_part, shot_type, play_pattern,
                        minute, score_state, is_goal
                    FROM shots
                    WHERE source_name = :src
                    ORDER BY id
                """),
                {"src": source_name},
            ).fetchall()

        if len(rows) < min_rows:
            self.logger.warning(
                "Only %d shots in DB — xG model may be undertrained (need >%d)",
                len(rows), min_rows,
            )

        records = []
        for row in rows:
            record = {
                "shot_id": row[0], "match_id": row[1],
                "distance_m": row[4], "angle_deg": row[5],
                "body_part": row[6], "shot_type": row[7],
                "play_pattern": row[8], "minute": row[9],
                "score_state": row[10], "is_goal": row[11],
            }
            features = self._extract_shot_features(record)
            features["shot_id"]  = row[0]
            features["match_id"] = row[1]
            records.append(features)

        df = pd.DataFrame(records)
        self.logger.info(
            "xG training dataset: %d shots, goal_rate=%.3f",
            len(df),
            df["is_goal"].mean() if len(df) > 0 else 0.0,
        )
        return df

    # ------------------------------------------------------------------
    # Team xG aggregation
    # ------------------------------------------------------------------

    def compute_team_xg_aggregates(self, match_id: int) -> dict[int, dict]:
        """
        Sum xG values for all shots in a match, grouped by team.
        Writes totals back to the events table.
        Returns {team_id: {xg_total, xga_total, shot_count}}.
        """
        with self.session() as s:
            rows = s.execute(
                text("""
                    SELECT team_id, SUM(xg_value) AS xg_total, COUNT(*) AS shots
                    FROM shots
                    WHERE match_id = :mid AND xg_value IS NOT NULL
                    GROUP BY team_id
                """),
                {"mid": match_id},
            ).fetchall()

            # Map team → xG
            team_xg = {r[0]: {"xg_total": float(r[1] or 0), "shots": int(r[2])} for r in rows}

            # Get both teams for this match
            match = s.execute(
                text("SELECT home_team_id, away_team_id FROM matches WHERE id = :mid"),
                {"mid": match_id},
            ).fetchone()

            if not match:
                return team_xg

            home_id, away_id = match[0], match[1]

            home_xg = team_xg.get(home_id, {}).get("xg_total", 0.0)
            away_xg = team_xg.get(away_id, {}).get("xg_total", 0.0)

            # Write xg_total and xga_total to events table
            for team_id, opp_xg in [(home_id, away_xg), (away_id, home_xg)]:
                team_xg_val = team_xg.get(team_id, {}).get("xg_total", 0.0)
                s.execute(
                    text("""
                        UPDATE events
                        SET xg_total  = :xg,
                            xga_total = :xga,
                            updated_at = NOW()
                        WHERE match_id = :mid AND team_id = :tid
                    """),
                    {"xg": team_xg_val, "xga": opp_xg, "mid": match_id, "tid": team_id},
                )

            return team_xg

    # ------------------------------------------------------------------
    # compute_all: extract features for all unprocessed shots
    # ------------------------------------------------------------------

    def compute_all(self, as_of_date: date, **kwargs) -> list[FeatureResult]:
        """
        Extract features for all shots and return as FeatureResult list.
        Primary use: building training data. Does not write to DB
        (xG values are written by the xG model after training).
        """
        with self.session() as s:
            shot_ids = [
                r[0] for r in s.execute(
                    text("""
                        SELECT id FROM shots
                        WHERE xg_value IS NULL
                        ORDER BY id
                        LIMIT 50000
                    """)
                ).fetchall()
            ]

        self.logger.info("Computing features for %d unscored shots", len(shot_ids))
        results = []
        for sid in shot_ids:
            try:
                result = self.compute(sid, as_of_date)
                results.append(result)
            except Exception as e:
                self.logger.debug("xG feature extraction failed for shot %d: %s", sid, e)

        return results

    def write_to_db(self, session: Session, result: FeatureResult) -> None:
        """
        xG features are written back to shots.xg_value after model inference.
        This method is a no-op here — the xG model writes the prediction.
        Call compute_team_xg_aggregates() after model inference to update events.
        """
        pass   # handled by xG model inference pipeline


# ---------------------------------------------------------------------------
# Convenience: feature name list for external use
# ---------------------------------------------------------------------------

def get_xg_feature_names() -> list[str]:
    """Return the ordered list of feature names for the xG model."""
    return list(XG_ALL_FEATURES)
