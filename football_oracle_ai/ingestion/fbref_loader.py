"""
Football Oracle AI — FBref Loader
Module 2: Data Ingestion

Source:   FBref (football-reference.com) via soccerdata library
          https://github.com/probberechts/soccerdata

Responsibilities:
  - Load player-level match stats (goals, assists, xG, xA, minutes, progressive actions)
  - Load team-level match stats (possession, passes, shots)
  - Write to player_form raw data (aggregated by feature engineering layer)
  - Enrich player records with DOB and position
  - Support incremental updates from last ingested date

Required:
  pip install soccerdata
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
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

logger = get_logger("fbref_loader")

try:
    import soccerdata as sd
    SOCCERDATA_AVAILABLE = True
except ImportError:
    SOCCERDATA_AVAILABLE = False
    logger.warning("soccerdata not installed. Run: pip install soccerdata")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# FBref league codes for international tournaments
FBREF_LEAGUES = [
    "FIFA World Cup",
    "UEFA Euro",
    "Copa America",
]

FBREF_SEASONS = list(range(2010, 2026))   # backfill from 2010

# Column mapping: FBref stat name → our internal name
PLAYER_STAT_MAP = {
    "goals":             "goals",
    "assists":           "assists",
    "xg":                "xg",
    "xa":                "xa",
    "minutes":           "minutes_played",
    "progressive_carries": "progressive_carries",
    "progressive_passes":  "progressive_passes",
    "shots":             "shots_total",
    "key_passes":        "key_passes",
}

TEAM_STAT_MAP = {
    "poss":      "possession_pct",
    "passes":    "passes_total",
    "passes_pct": "pass_accuracy",
    "shots":     "shots_total",
    "shots_on_target": "shots_on_target",
    "corners":   "corners",
    "fouls":     "fouls_committed",
    "yellow_cards": "yellow_cards",
    "red_cards":    "red_cards",
}


# ---------------------------------------------------------------------------
# FBref Player Stats Loader
# ---------------------------------------------------------------------------

class FBrefLoader(BaseLoader):
    """
    Loads per-match player and team statistics from FBref.

    Two entity modes:
      entity_type='player_match_stats'  → raw player stats per match
      entity_type='team_match_stats'    → raw team stats per match (events table)

    Run player stats first, then team stats.
    """

    source_name = "fbref"
    entity_type = "player_match_stats"

    def __init__(
        self,
        leagues: list[str] | None = None,
        seasons: list[int] | None = None,
        *,
        dry_run: bool = False,
        batch_size: int = 500,
        from_date: date | None = None,
    ) -> None:
        super().__init__(dry_run=dry_run, batch_size=batch_size)
        self.leagues    = leagues or FBREF_LEAGUES
        self.seasons    = seasons or FBREF_SEASONS
        self.from_date  = from_date

        if not SOCCERDATA_AVAILABLE:
            raise ImportError("soccerdata is required. Run: pip install soccerdata")

    # ------------------------------------------------------------------
    # fetch_raw
    # ------------------------------------------------------------------

    def fetch_raw(self) -> Iterator[dict[str, Any]]:
        for league in self.leagues:
            for season in self.seasons:
                yield from self._fetch_league_season(league, season)

    def _fetch_league_season(self, league: str, season: int) -> Iterator[dict[str, Any]]:
        self.logger.info("Fetching FBref player stats: %s %s", league, season)
        try:
            fbref = sd.FBref(leagues=[league], seasons=[season])
            df = fbref.read_player_match_stats(stat_type="standard")
        except Exception as e:
            self.logger.warning("FBref fetch failed for %s %s: %s", league, season, e)
            return

        if df is None or df.empty:
            self.logger.debug("No data for %s %s", league, season)
            return

        df = df.reset_index()

        for _, row in df.iterrows():
            # Parse match date for incremental filtering
            match_date_raw = row.get("date") or row.get("Date")
            match_date: date | None = None
            if pd.notna(match_date_raw):
                try:
                    match_date = pd.to_datetime(match_date_raw).date()
                except Exception:
                    pass

            if self.from_date and match_date and match_date < self.from_date:
                continue

            yield {
                "league":           league,
                "season":           season,
                "match_date":       match_date,
                "player_name":      self._safe_str(row, "player"),
                "team_name":        self._safe_str(row, "team"),
                "opponent_name":    self._safe_str(row, "opponent"),
                "home_away":        self._safe_str(row, "home_away"),   # 'Home' or 'Away'

                # stats
                "goals":                self._safe_int(row, "goals"),
                "assists":              self._safe_int(row, "assists"),
                "xg":                   self._safe_float(row, "xg"),
                "xa":                   self._safe_float(row, "xa"),
                "minutes_played":       self._safe_int(row, "minutes"),
                "progressive_carries":  self._safe_int(row, "progressive_carries"),
                "progressive_passes":   self._safe_int(row, "progressive_passes"),
                "shots_total":          self._safe_int(row, "shots"),
                "key_passes":           self._safe_int(row, "key_passes"),

                # match context
                "match_source_id":  self._make_match_source_id(row),
                "player_source_id": f"fbref_p_{self._safe_str(row, 'player_id') or self._safe_str(row, 'player')}",
            }

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self, record: dict[str, Any]) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        if not record.get("player_name"):
            result.add_error("Missing player_name")
            return result

        if not record.get("team_name"):
            result.add_error("Missing team_name")
            return result

        # Sanity: minutes should be 0–120
        mins = record.get("minutes_played")
        if mins is not None and not (0 <= mins <= 120):
            result.add_warning(f"Unusual minutes value: {mins}")

        # Goals should be non-negative
        goals = record.get("goals")
        if goals is not None and goals < 0:
            result.add_error(f"Negative goals: {goals}")
            return result

        # xG should be in plausible range
        xg = record.get("xg")
        if xg is not None and not (0.0 <= xg <= 5.0):
            result.add_warning(f"xG out of expected range: {xg}")

        return result

    # ------------------------------------------------------------------
    # upsert
    # ------------------------------------------------------------------

    def upsert(self, session: Session, record: dict[str, Any], stats: IngestionStats) -> None:
        team_id   = self._resolve_team(session, record["team_name"])
        player_id = self._resolve_player(session, record["player_name"], team_id)

        if not record.get("match_date"):
            stats.records_skipped += 1
            return

        # We store per-match raw stats directly into player_form with window=1
        # (the feature engineering layer will produce rolling aggregates later)
        existing = session.execute(
            text("""
                SELECT id FROM player_form
                WHERE player_id = :pid
                  AND as_of_date = :dt
                  AND window_matches = 1
            """),
            {"pid": player_id, "dt": record["match_date"]},
        ).fetchone()

        if existing:
            # Update if stats differ
            session.execute(
                text("""
                    UPDATE player_form SET
                        goals = :g, assists = :a, xg = :xg, xa = :xa,
                        minutes_played = :mp,
                        progressive_carries = :pc, progressive_passes = :pp,
                        shots_total = :st, key_passes = :kp,
                        updated_at = NOW()
                    WHERE id = :id
                """),
                {
                    "g": record.get("goals", 0), "a": record.get("assists", 0),
                    "xg": record.get("xg"), "xa": record.get("xa"),
                    "mp": record.get("minutes_played", 0),
                    "pc": record.get("progressive_carries"), "pp": record.get("progressive_passes"),
                    "st": record.get("shots_total"), "kp": record.get("key_passes"),
                    "id": existing[0],
                },
            )
            stats.records_updated += 1
        else:
            session.execute(
                text("""
                    INSERT INTO player_form (
                        player_id, team_id, as_of_date, window_matches,
                        goals, assists, xg, xa, minutes_played,
                        progressive_carries, progressive_passes,
                        shots_total, key_passes,
                        source_name
                    ) VALUES (
                        :pid, :tid, :dt, 1,
                        :g, :a, :xg, :xa, :mp,
                        :pc, :pp,
                        :st, :kp,
                        'fbref'
                    )
                """),
                {
                    "pid": player_id, "tid": team_id, "dt": record["match_date"],
                    "g": record.get("goals", 0), "a": record.get("assists", 0),
                    "xg": record.get("xg"), "xa": record.get("xa"),
                    "mp": record.get("minutes_played", 0),
                    "pc": record.get("progressive_carries"), "pp": record.get("progressive_passes"),
                    "st": record.get("shots_total"), "kp": record.get("key_passes"),
                },
            )
            stats.records_inserted += 1

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------

    def _resolve_team(self, session: Session, name: str) -> int:
        row = session.execute(
            text("SELECT id FROM teams WHERE name ILIKE :n LIMIT 1"), {"n": name}
        ).fetchone()
        if row:
            return row[0]
        # Create minimal team record
        result = session.execute(
            text("""
                INSERT INTO teams (name, country_code, source_name)
                VALUES (:n, :c, 'fbref')
                ON CONFLICT (country_code) DO UPDATE SET name = EXCLUDED.name
                RETURNING id
            """),
            {"n": name, "c": self._name_to_code(name, session)},
        )
        return result.fetchone()[0]

    def _resolve_player(self, session: Session, name: str, team_id: int) -> int:
        row = session.execute(
            text("SELECT id FROM players WHERE name ILIKE :n AND team_id = :tid LIMIT 1"),
            {"n": name, "tid": team_id},
        ).fetchone()
        if row:
            return row[0]
        result = session.execute(
            text("""
                INSERT INTO players (name, team_id, source_name)
                VALUES (:n, :tid, 'fbref')
                RETURNING id
            """),
            {"n": name, "tid": team_id},
        )
        return result.fetchone()[0]

    def _name_to_code(self, name: str, session: Session) -> str:
        base = "".join(c for c in name.upper() if c.isalpha())[:3].ljust(3, "X")
        candidate = base
        suffix = 1
        while session.execute(
            text("SELECT 1 FROM teams WHERE country_code = :c"), {"c": candidate}
        ).fetchone():
            candidate = base[:2] + str(suffix)
            suffix += 1
        return candidate

    def _make_match_source_id(self, row: pd.Series) -> str:
        date_str  = str(row.get("date", row.get("Date", "unknown")))[:10]
        home_team = str(row.get("home_team", row.get("team", "home"))).replace(" ", "_").lower()
        away_team = str(row.get("away_team", row.get("opponent", "away"))).replace(" ", "_").lower()
        return f"{date_str}_{home_team}_vs_{away_team}"

    @staticmethod
    def _safe_str(row: pd.Series, key: str) -> str:
        val = row.get(key)
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return ""
        return str(val).strip()

    @staticmethod
    def _safe_int(row: pd.Series, key: str) -> int | None:
        val = row.get(key)
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        try:
            return int(val)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _safe_float(row: pd.Series, key: str) -> float | None:
        val = row.get(key)
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        try:
            return round(float(val), 4)
        except (ValueError, TypeError):
            return None
