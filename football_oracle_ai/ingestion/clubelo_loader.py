"""
Football Oracle AI — ClubElo Loader
Module 2: Data Ingestion

Source:   clubelo.com API
          http://api.clubelo.com/{team_name}

Status:   OPTIONAL / SECONDARY
          Per architecture decision, international Elo is derived from historical
          results by FixturesLoader (FIFA-style). This loader exists for:
            1. Importing club-level Elo data (if club features are added later)
            2. Optional cross-validation of derived international Elo
            3. Future extension: external international Elo import

The loader is fully functional but is NOT part of the core daily pipeline.
It can be invoked manually or scheduled separately.

API format: CSV with columns
    Rank, Club, Country, Level, Elo, From, To
"""

from __future__ import annotations

import io
import time
from datetime import date, datetime, timezone
from typing import Any, Iterator

import pandas as pd
import requests
from sqlalchemy import text
from sqlalchemy.orm import Session

from ingestion.base_loader import (
    BaseLoader,
    IngestionStats,
    ValidationResult,
    get_logger,
)

logger = get_logger("clubelo_loader")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CLUBELO_API_BASE = "http://api.clubelo.com"
REQUEST_TIMEOUT  = 15   # seconds
RATE_LIMIT_DELAY = 0.5  # seconds between requests (be polite to the API)

# International teams to cross-validate (optional)
INTERNATIONAL_TEAM_NAMES: list[str] = []  # populate if external Elo cross-validation wanted


# ---------------------------------------------------------------------------
# ClubElo Loader
# ---------------------------------------------------------------------------

class ClubEloLoader(BaseLoader):
    """
    Loads club Elo ratings from clubelo.com for a given list of teams.

    NOTE: This loader stores ratings in a separate notes field and does NOT
    overwrite the derived international Elo ratings in the elo_ratings table.
    Use source_name='clubelo' to distinguish from derived ratings.

    Usage:
        loader = ClubEloLoader(team_names=["Barcelona", "Manchester City"])
        stats = loader.run()
    """

    source_name = "clubelo"
    entity_type = "club_elo"

    def __init__(
        self,
        team_names: list[str] | None = None,
        *,
        dry_run: bool = False,
        batch_size: int = 100,
        as_of_date: date | None = None,
    ) -> None:
        super().__init__(dry_run=dry_run, batch_size=batch_size)
        self.team_names  = team_names or INTERNATIONAL_TEAM_NAMES
        self.as_of_date  = as_of_date or date.today()

        if not self.team_names:
            self.logger.warning(
                "ClubEloLoader initialised with no team_names. "
                "This loader is optional — set team_names to activate."
            )

    # ------------------------------------------------------------------
    # fetch_raw
    # ------------------------------------------------------------------

    def fetch_raw(self) -> Iterator[dict[str, Any]]:
        if not self.team_names:
            self.logger.info("No team names configured — ClubEloLoader skipping fetch.")
            return

        for team_name in self.team_names:
            result = self._fetch_team(team_name)
            if result:
                yield result
            time.sleep(RATE_LIMIT_DELAY)

    def _fetch_team(self, team_name: str) -> dict[str, Any] | None:
        """Fetch latest Elo for a single team from clubelo.com API."""
        url = f"{CLUBELO_API_BASE}/{team_name.replace(' ', '')}"
        try:
            resp = requests.get(url, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
        except requests.RequestException as e:
            self.logger.warning("ClubElo request failed for %s: %s", team_name, e)
            return None

        try:
            df = pd.read_csv(io.StringIO(resp.text))
        except Exception as e:
            self.logger.warning("Failed to parse ClubElo response for %s: %s", team_name, e)
            return None

        if df.empty:
            self.logger.debug("No ClubElo data for %s", team_name)
            return None

        # Most recent entry
        df = df.sort_values("To", ascending=False).head(1)
        row = df.iloc[0]

        return {
            "club_name":    team_name,
            "elo":          self._safe_float(row, "Elo"),
            "rank":         self._safe_int(row, "Rank"),
            "country":      str(row.get("Country", "")).strip(),
            "level":        self._safe_int(row, "Level"),
            "valid_from":   str(row.get("From", "")).strip(),
            "valid_to":     str(row.get("To", "")).strip(),
            "source_id":    f"clubelo_{team_name.replace(' ', '_').lower()}_{self.as_of_date}",
        }

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self, record: dict[str, Any]) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        if not record.get("club_name"):
            result.add_error("Missing club_name")
            return result

        elo = record.get("elo")
        if elo is None:
            result.add_error("Missing Elo value")
            return result

        if not (500 <= elo <= 2500):
            result.add_warning(f"Elo value out of typical range: {elo}")

        return result

    # ------------------------------------------------------------------
    # upsert
    # ------------------------------------------------------------------

    def upsert(self, session: Session, record: dict[str, Any], stats: IngestionStats) -> None:
        """
        Store ClubElo rating in elo_ratings table with source_name='clubelo'.
        Does NOT affect derived international Elo ratings.
        """
        team_id = self._resolve_team(session, record["club_name"])

        existing = session.execute(
            text("""
                SELECT id FROM elo_ratings
                WHERE team_id = :tid AND source_name = 'clubelo' AND source_id = :sid
            """),
            {"tid": team_id, "sid": record["source_id"]},
        ).fetchone()

        if existing:
            stats.duplicates_detected += 1
            stats.records_skipped += 1
            return

        elo_val = float(record["elo"])

        session.execute(
            text("""
                INSERT INTO elo_ratings (
                    team_id, rating_date,
                    elo_before, elo_after,
                    source_name, notes
                ) VALUES (
                    :tid, :dt,
                    :elo, :elo,
                    'clubelo',
                    :notes
                )
            """),
            {
                "tid":   team_id,
                "dt":    self.as_of_date,
                "elo":   elo_val,
                "notes": f"rank={record.get('rank')} country={record.get('country')} level={record.get('level')}",
            },
        )
        stats.records_inserted += 1

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_team(self, session: Session, name: str) -> int:
        row = session.execute(
            text("SELECT id FROM teams WHERE name ILIKE :n LIMIT 1"), {"n": name}
        ).fetchone()
        if row:
            return row[0]
        code = self._name_to_code(name, session)
        result = session.execute(
            text("""
                INSERT INTO teams (name, country_code, source_name)
                VALUES (:n, :c, 'clubelo')
                ON CONFLICT (country_code) DO UPDATE SET name = EXCLUDED.name
                RETURNING id
            """),
            {"n": name, "c": code},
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

    @staticmethod
    def _safe_float(row: pd.Series, key: str) -> float | None:
        val = row.get(key)
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _safe_int(row: pd.Series, key: str) -> int | None:
        val = row.get(key)
        try:
            return int(val)
        except (TypeError, ValueError):
            return None
