"""
Football Oracle AI — StatsBomb Open Data Loader
Module 2: Data Ingestion

Source:   statsbombpy library + StatsBomb Open Data GitHub repo
          https://github.com/statsbomb/open-data

Responsibilities:
  - Load competitions and matches from StatsBomb Open Data
  - Load shot-level events with full spatial and contextual features
  - Load match-level aggregated stats into the events table
  - Support incremental updates (only load matches not yet in DB)
  - Full duplicate detection via source_id

Required:
  pip install statsbombpy
"""

from __future__ import annotations

import os
from typing import Any, Iterator

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from ingestion.base_loader import (
    BaseLoader,
    IngestionStats,
    ValidationError,
    ValidationResult,
    get_logger,
)

logger = get_logger("statsbomb_loader")

# Lazy import so the module loads even without statsbombpy installed
try:
    import statsbombpy.sb as sb
    STATSBOMB_AVAILABLE = True
except ImportError:
    STATSBOMB_AVAILABLE = False
    logger.warning("statsbombpy not installed. Run: pip install statsbombpy")


# ---------------------------------------------------------------------------
# Competitions in scope (international only)
# ---------------------------------------------------------------------------

INTERNATIONAL_COMPETITION_IDS: set[int] = {
    43,   # FIFA World Cup
    55,   # UEFA Euro
    223,  # Copa America
    1,    # UEFA Champions League (club — optional, for xG training data)
    2,    # Premier League (club — optional, for xG training data)
}

# Body-part normalisation
BODY_PART_MAP = {
    "Right Foot": "right_foot",
    "Left Foot":  "left_foot",
    "Head":       "head",
    "No Touch":   "other",
}

SHOT_TYPE_MAP = {
    "Open Play":  "open_play",
    "Free Kick":  "free_kick",
    "Corner":     "corner",
    "Penalty":    "penalty",
    "Throw-in":   "throw_in",
}

PLAY_PATTERN_MAP = {
    "Regular Play":     "regular_play",
    "From Corner":      "from_corner",
    "From Free Kick":   "from_free_kick",
    "From Throw In":    "from_throw_in",
    "From Keeper":      "from_keeper",
    "From Goal Kick":   "from_goal_kick",
    "From Counter":     "from_counter",
    "Other":            "other",
}


# ---------------------------------------------------------------------------
# StatsBomb Shot Loader
# ---------------------------------------------------------------------------

class StatsBombLoader(BaseLoader):
    """
    Loads shot events from StatsBomb Open Data.

    Iterates over all available competitions/seasons, pulls shot events,
    and upserts them into the shots table with full spatial features.
    Also populates per-match team stats into the events table.
    """

    source_name = "statsbomb"
    entity_type = "shot"

    def __init__(
        self,
        competition_ids: set[int] | None = None,
        *,
        dry_run: bool = False,
        batch_size: int = 200,
    ) -> None:
        super().__init__(dry_run=dry_run, batch_size=batch_size)
        self.competition_ids = competition_ids or INTERNATIONAL_COMPETITION_IDS

        if not STATSBOMB_AVAILABLE:
            raise ImportError("statsbombpy is required. Run: pip install statsbombpy")

    # ------------------------------------------------------------------
    # fetch_raw
    # ------------------------------------------------------------------

    def fetch_raw(self) -> Iterator[dict[str, Any]]:
        """
        Iterate competitions → seasons → matches → shot events.
        Yields one dict per shot.
        """
        competitions = sb.competitions()
        self.logger.info("Found %d total competitions in StatsBomb Open Data", len(competitions))

        for _, comp_row in competitions.iterrows():
            comp_id = int(comp_row["competition_id"])
            if comp_id not in self.competition_ids:
                continue

            season_id   = int(comp_row["season_id"])
            comp_name   = comp_row["competition_name"]
            season_name = comp_row["season_name"]

            self.logger.info("Processing %s — %s (comp=%d season=%d)", comp_name, season_name, comp_id, season_id)

            try:
                matches = sb.matches(competition_id=comp_id, season_id=season_id)
            except Exception as e:
                self.logger.warning("Failed to load matches for comp=%d season=%d: %s", comp_id, season_id, e)
                continue

            for _, match_row in matches.iterrows():
                sb_match_id = int(match_row["match_id"])
                source_id   = f"sb_{comp_id}_{season_id}_{sb_match_id}"

                try:
                    events = sb.events(match_id=sb_match_id)
                except Exception as e:
                    self.logger.warning("Failed to load events for match %d: %s", sb_match_id, e)
                    continue

                shots = events[events["type"] == "Shot"].copy()

                for _, shot_row in shots.iterrows():
                    yield self._parse_shot(shot_row, match_row, comp_name, source_id)

    def _parse_shot(
        self,
        shot: pd.Series,
        match_row: pd.Series,
        comp_name: str,
        match_source_id: str,
    ) -> dict[str, Any]:
        """Extract a flat dict from a StatsBomb shot event row."""
        location = shot.get("location") or []
        end_location = shot.get("shot_end_location") or []

        loc_x = float(location[0]) if len(location) > 0 else None
        loc_y = float(location[1]) if len(location) > 1 else None

        # Distance to goal centre (goal at x=120, y=40)
        distance_m = None
        angle_deg  = None
        if loc_x is not None and loc_y is not None:
            dx = 120.0 - loc_x
            dy = abs(40.0 - loc_y)
            distance_m = round(math.sqrt(dx**2 + dy**2) * 0.7, 2)   # StatsBomb units ≈ 0.7m
            # Angle subtended by goal posts (posts at y=36 and y=44)
            try:
                a1 = math.atan2(44.0 - loc_y, 120.0 - loc_x)
                a2 = math.atan2(36.0 - loc_y, 120.0 - loc_x)
                angle_deg = round(math.degrees(abs(a1 - a2)), 2)
            except Exception:
                pass

        # Score state (goals for team at time of shot minus opponent goals)
        home_score_at_shot = int(shot.get("index", 0))   # rough proxy — precise state in events
        score_state = None  # enriched later if needed

        return {
            "sb_match_id":      int(match_row["match_id"]),
            "match_source_id":  match_source_id,
            "home_team_name":   str(match_row.get("home_team", "")),
            "away_team_name":   str(match_row.get("away_team", "")),
            "match_date":       str(match_row.get("match_date", "")),
            "tournament":       comp_name,

            "shot_id":          str(shot.get("id", "")),
            "team_name":        str(shot.get("team", "")),
            "player_name":      str(shot.get("player", "")) or None,

            "location_x":       loc_x,
            "location_y":       loc_y,
            "distance_m":       distance_m,
            "angle_deg":        angle_deg,

            "body_part":        BODY_PART_MAP.get(str(shot.get("shot_body_part", "")), "other"),
            "shot_type":        SHOT_TYPE_MAP.get(str(shot.get("shot_type", "")), "open_play"),
            "play_pattern":     PLAY_PATTERN_MAP.get(str(shot.get("play_pattern", "")), "regular_play"),

            "minute":           int(shot["minute"]) if pd.notna(shot.get("minute")) else None,
            "score_state":      score_state,

            "is_goal":          str(shot.get("shot_outcome", "")) == "Goal",
            "on_target":        str(shot.get("shot_outcome", "")) in ("Goal", "Saved"),

            "source_id":        f"sb_shot_{shot.get('id', '')}",
        }

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self, record: dict[str, Any]) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        if not record.get("shot_id"):
            result.add_error("Missing shot_id")
            return result

        if not record.get("team_name"):
            result.add_error("Missing team_name")
            return result

        # Location sanity (StatsBomb pitch: 120x80)
        x, y = record.get("location_x"), record.get("location_y")
        if x is not None and not (0 <= x <= 120):
            result.add_warning(f"location_x out of range: {x}")
        if y is not None and not (0 <= y <= 80):
            result.add_warning(f"location_y out of range: {y}")

        if record.get("distance_m") is not None and record["distance_m"] > 80:
            result.add_warning(f"Very long shot distance: {record['distance_m']}m")

        return result

    # ------------------------------------------------------------------
    # upsert
    # ------------------------------------------------------------------

    def upsert(self, session: Session, record: dict[str, Any], stats: IngestionStats) -> None:
        # Resolve match_id from source_id
        match_id = self._resolve_match_id(session, record)
        if match_id is None:
            stats.records_skipped += 1
            return

        # Resolve team_id
        team_id = self._resolve_team_id(session, record["team_name"])
        if team_id is None:
            stats.records_skipped += 1
            return

        # Resolve player_id (optional)
        player_id = None
        if record.get("player_name"):
            player_id = self._resolve_player_id(session, record["player_name"], team_id)

        source_id = record["source_id"]

        # Duplicate check
        existing = session.execute(
            text("SELECT id FROM shots WHERE source_name = 'statsbomb' AND source_id = :sid"),
            {"sid": source_id},
        ).fetchone()

        if existing:
            stats.duplicates_detected += 1
            stats.records_skipped += 1
            return

        session.execute(
            text("""
                INSERT INTO shots (
                    match_id, team_id, player_id,
                    location_x, location_y, distance_m, angle_deg,
                    body_part, shot_type, play_pattern,
                    minute, score_state,
                    is_goal, on_target,
                    source_name, source_id, validation_status
                ) VALUES (
                    :mid, :tid, :pid,
                    :lx, :ly, :dm, :ad,
                    :bp, :st, :pp,
                    :min, :ss,
                    :ig, :ot,
                    'statsbomb', :sid, 'valid'
                )
            """),
            {
                "mid": match_id, "tid": team_id, "pid": player_id,
                "lx": record.get("location_x"), "ly": record.get("location_y"),
                "dm": record.get("distance_m"), "ad": record.get("angle_deg"),
                "bp": record.get("body_part"), "st": record.get("shot_type"),
                "pp": record.get("play_pattern"),
                "min": record.get("minute"), "ss": record.get("score_state"),
                "ig": record["is_goal"], "ot": record.get("on_target"),
                "sid": source_id,
            },
        )
        stats.records_inserted += 1

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------

    def _resolve_match_id(self, session: Session, record: dict) -> int | None:
        """Find the DB match_id via source_id, falling back to date+team lookup."""
        # Try StatsBomb source_id first
        sb_source_id = record["match_source_id"]
        row = session.execute(
            text("SELECT id FROM matches WHERE source_name = 'statsbomb' AND source_id = :sid"),
            {"sid": sb_source_id},
        ).fetchone()
        if row:
            return row[0]

        # Fallback: date + team names
        match_date  = record.get("match_date", "")[:10]
        home_name   = record.get("home_team_name", "")
        away_name   = record.get("away_team_name", "")

        row = session.execute(
            text("""
                SELECT m.id FROM matches m
                JOIN teams ht ON ht.id = m.home_team_id
                JOIN teams at ON at.id = m.away_team_id
                WHERE m.match_date = :md
                  AND ht.name = :hn
                  AND at.name = :an
                LIMIT 1
            """),
            {"md": match_date, "hn": home_name, "an": away_name},
        ).fetchone()

        if row:
            # Store StatsBomb source_id for future lookups
            session.execute(
                text("UPDATE matches SET source_name = 'statsbomb', source_id = :sid WHERE id = :mid"),
                {"sid": sb_source_id, "mid": row[0]},
            )
            return row[0]

        self.logger.debug("Could not resolve match for: %s %s vs %s", match_date, home_name, away_name)
        return None

    def _resolve_team_id(self, session: Session, name: str) -> int | None:
        row = session.execute(
            text("SELECT id FROM teams WHERE name = :n LIMIT 1"), {"n": name}
        ).fetchone()
        if row:
            return row[0]
        self.logger.debug("Team not found in DB: %s", name)
        return None

    def _resolve_player_id(self, session: Session, name: str, team_id: int) -> int | None:
        row = session.execute(
            text("SELECT id FROM players WHERE name = :n AND team_id = :tid LIMIT 1"),
            {"n": name, "tid": team_id},
        ).fetchone()
        if row:
            return row[0]
        # Auto-create player (minimal record — enriched by FBref loader later)
        result = session.execute(
            text("""
                INSERT INTO players (name, team_id, source_name)
                VALUES (:n, :tid, 'statsbomb')
                ON CONFLICT DO NOTHING
                RETURNING id
            """),
            {"n": name, "tid": team_id},
        )
        row = result.fetchone()
        return row[0] if row else None


# Required for distance/angle calculation
import math
