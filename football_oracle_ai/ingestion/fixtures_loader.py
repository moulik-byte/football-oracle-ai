"""
Football Oracle AI — Historical International Results Loader
Module 2: Data Ingestion

Source:   kaggle/rsssf/martj42 international_results dataset
          (CSV: results.csv, shootouts.csv, goalscorers.csv)
          Expected location: data/raw/international_results/

Responsibilities:
  - Load all historical international match results
  - Upsert teams and matches into the database
  - Trigger Elo recalculation after each completed match
  - Support full historical backfill + incremental updates
  - Track source, detect duplicates, validate data quality

Elo Implementation (FIFA-style):
  K-factor varies by match importance:
    World Cup final/semi:  60
    World Cup other:       50
    Continental final:     40
    Continental qualifier: 35
    Friendly:              20
  Starting rating:         1500
  Home advantage:          100 points added to home team Elo for expected score
"""

from __future__ import annotations

import math
import os
from datetime import date, datetime, timezone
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

logger = get_logger("fixtures_loader")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_DIR = Path(os.environ.get("DATA_DIR", "data/raw/international_results"))

STARTING_ELO = 1500.0
HOME_ADVANTAGE = 100.0   # Elo points added to home team expected score

# K-factors by match importance
K_FACTORS: dict[str, float] = {
    "FIFA World Cup":               60.0,
    "UEFA Euro":                    45.0,
    "Copa America":                 45.0,
    "Africa Cup of Nations":        45.0,
    "Asian Cup":                    45.0,
    "CONCACAF Gold Cup":            40.0,
    "UEFA Nations League":          40.0,
    "FIFA World Cup qualification": 40.0,
    "UEFA Euro qualification":      35.0,
    "Friendly":                     20.0,
    "default":                      30.0,
}

# Map raw tournament strings to match_stage ENUM
STAGE_MAP: dict[str, str] = {
    "group stage":       "group_stage",
    "round of 16":       "round_of_16",
    "quarter-finals":    "quarter_final",
    "semi-finals":       "semi_final",
    "third place":       "third_place",
    "final":             "final",
    "qualification":     "qualifier",
    "friendly":          "friendly",
}


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

class FixturesLoader(BaseLoader):
    """
    Loads historical international match results.

    Ingestion order:
      1. results.csv    → teams + matches
      2. shootouts.csv  → penalty shootout results (patches matches)
      3. Elo backfill   → recalculates ratings chronologically
    """

    source_name = "historical_results"
    entity_type = "match"

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        *,
        recalculate_elo: bool = True,
        dry_run: bool = False,
        batch_size: int = 500,
        from_date: date | None = None,
    ) -> None:
        super().__init__(dry_run=dry_run, batch_size=batch_size)
        self.data_dir         = data_dir
        self.recalculate_elo  = recalculate_elo
        self.from_date        = from_date   # for incremental runs

        # In-memory Elo state during backfill
        self._elo_state: dict[int, float] = {}   # team_id → current Elo

    # ------------------------------------------------------------------
    # fetch_raw
    # ------------------------------------------------------------------

    def fetch_raw(self) -> Iterator[dict[str, Any]]:
        results_path    = self.data_dir / "results.csv"
        shootouts_path  = self.data_dir / "shootouts.csv"

        if not results_path.exists():
            raise FileNotFoundError(
                f"results.csv not found at {results_path}. "
                "Download from: https://github.com/martj42/international_results"
            )

        self.logger.info("Reading results from %s", results_path)
        df = pd.read_csv(
            results_path,
            dtype={
                "home_team": str,
                "away_team": str,
                "tournament": str,
                "city": str,
                "country": str,
                "neutral": bool,
            },
            parse_dates=["date"],
        )
        self.logger.info("Loaded %d raw match records", len(df))

        # Merge shootout data if available
        if shootouts_path.exists():
            shootouts = pd.read_csv(shootouts_path, parse_dates=["date"])
            df = df.merge(
                shootouts[["date", "home_team", "away_team", "winner"]],
                on=["date", "home_team", "away_team"],
                how="left",
            )
            self.logger.info("Merged shootout data for penalty results")
        else:
            df["winner"] = None
            self.logger.warning("shootouts.csv not found — penalty results will be missing")

        # Incremental filter
        if self.from_date:
            df = df[df["date"].dt.date >= self.from_date]
            self.logger.info("Incremental mode: processing %d records from %s", len(df), self.from_date)

        # Sort chronologically — required for correct Elo propagation
        df = df.sort_values("date").reset_index(drop=True)

        for _, row in df.iterrows():
            yield {
                "match_date":   row["date"].date() if hasattr(row["date"], "date") else row["date"],
                "home_team":    str(row["home_team"]).strip(),
                "away_team":    str(row["away_team"]).strip(),
                "home_score":   int(row["home_score"]) if pd.notna(row.get("home_score")) else None,
                "away_score":   int(row["away_score"]) if pd.notna(row.get("away_score")) else None,
                "tournament":   str(row.get("tournament", "")).strip() or "Friendly",
                "city":         str(row.get("city", "")).strip() or None,
                "country":      str(row.get("country", "")).strip() or None,
                "neutral":      bool(row.get("neutral", False)),
                "pen_winner":   row.get("winner") if pd.notna(row.get("winner")) else None,
            }

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self, record: dict[str, Any]) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        if not record.get("home_team") or not record.get("away_team"):
            result.add_error("Missing team name")
            return result

        if record["home_team"] == record["away_team"]:
            result.add_error(f"Same team on both sides: {record['home_team']}")
            return result

        if not record.get("match_date"):
            result.add_error("Missing match_date")
            return result

        # Soft warnings
        if record.get("home_score") is None or record.get("away_score") is None:
            result.add_warning("Score missing — match may be incomplete")

        if record.get("home_score") is not None and record["home_score"] > 20:
            result.add_warning(f"Unusually high home score: {record['home_score']}")

        return result

    # ------------------------------------------------------------------
    # upsert
    # ------------------------------------------------------------------

    def upsert(self, session: Session, record: dict[str, Any], stats: IngestionStats) -> None:
        home_id = self._ensure_team(session, record["home_team"])
        away_id = self._ensure_team(session, record["away_team"])

        stage = self._resolve_stage(record["tournament"])
        source_id = self._make_source_id(record)

        # Check for existing match
        existing = session.execute(
            text("SELECT id, home_score, away_score FROM matches WHERE source_name = 'historical_results' AND source_id = :sid"),
            {"sid": source_id},
        ).fetchone()

        match_id: int

        if existing:
            # Update scores if they've now been filled in
            if existing[1] != record.get("home_score") or existing[2] != record.get("away_score"):
                session.execute(
                    text("""
                        UPDATE matches
                        SET home_score = :hs, away_score = :as,
                            status = CASE WHEN :hs IS NOT NULL THEN 'completed'::match_status ELSE status END,
                            updated_at = NOW()
                        WHERE id = :mid
                    """),
                    {"hs": record.get("home_score"), "as": record.get("away_score"), "mid": existing[0]},
                )
                stats.records_updated += 1
            else:
                stats.duplicates_detected += 1
                stats.records_skipped += 1
            match_id = existing[0]
        else:
            result = session.execute(
                text("""
                    INSERT INTO matches (
                        home_team_id, away_team_id, match_date, tournament, stage,
                        neutral_venue, city, country,
                        home_score, away_score,
                        status, source_name, source_id, validation_status
                    ) VALUES (
                        :ht, :at, :md, :trn, :stg,
                        :nv, :city, :cty,
                        :hs, :as,
                        CASE WHEN :hs IS NOT NULL THEN 'completed'::match_status ELSE 'scheduled'::match_status END,
                        'historical_results', :sid, 'valid'
                    )
                    RETURNING id
                """),
                {
                    "ht": home_id, "at": away_id,
                    "md": record["match_date"],
                    "trn": record["tournament"],
                    "stg": stage,
                    "nv": record["neutral"],
                    "city": record.get("city"),
                    "cty": record.get("country"),
                    "hs": record.get("home_score"),
                    "as": record.get("away_score"),
                    "sid": source_id,
                },
            )
            match_id = result.fetchone()[0]
            stats.records_inserted += 1

        # Handle penalty shootout results
        if record.get("pen_winner") and record.get("home_score") is not None:
            home_name = record["home_team"]
            pen_home = 1 if record["pen_winner"] == home_name else 0
            pen_away = 0 if record["pen_winner"] == home_name else 1
            session.execute(
                text("UPDATE matches SET home_score_pen = :hp, away_score_pen = :ap WHERE id = :mid"),
                {"hp": pen_home, "ap": pen_away, "mid": match_id},
            )

        # Elo update for completed matches
        if self.recalculate_elo and record.get("home_score") is not None:
            self._update_elo(session, match_id, home_id, away_id, record)

    # ------------------------------------------------------------------
    # Elo engine
    # ------------------------------------------------------------------

    def _update_elo(
        self,
        session: Session,
        match_id: int,
        home_id: int,
        away_id: int,
        record: dict[str, Any],
    ) -> None:
        """
        Calculate and persist Elo changes for both teams after a match.
        Uses FIFA-style formula with variable K-factor and home advantage.
        """
        elo_home = self._get_team_elo(session, home_id)
        elo_away = self._get_team_elo(session, away_id)

        k = self._k_factor(record["tournament"])

        # Apply home advantage to expected score (neutral venues get no bonus)
        home_advantage = 0.0 if record.get("neutral") else HOME_ADVANTAGE
        expected_home = 1.0 / (1.0 + 10 ** ((elo_away - elo_home - home_advantage) / 400.0))
        expected_away = 1.0 - expected_home

        # Actual scores
        hs, as_ = record["home_score"], record["away_score"]
        if hs > as_:
            actual_home, actual_away = 1.0, 0.0
            result_home, result_away = "W", "L"
        elif hs < as_:
            actual_home, actual_away = 0.0, 1.0
            result_home, result_away = "L", "W"
        else:
            actual_home = actual_away = 0.5
            result_home = result_away = "D"

        # Goal difference multiplier (GoalDiff factor, FIFA-style)
        goal_diff = abs(hs - as_)
        gd_multiplier = self._goal_diff_multiplier(goal_diff)

        change_home = k * gd_multiplier * (actual_home - expected_home)
        change_away = k * gd_multiplier * (actual_away - expected_away)

        new_elo_home = round(elo_home + change_home, 2)
        new_elo_away = round(elo_away + change_away, 2)

        match_date = record["match_date"]

        for team_id, elo_before, elo_after, result, opp_id in [
            (home_id, elo_home, new_elo_home, result_home, away_id),
            (away_id, elo_away, new_elo_away, result_away, home_id),
        ]:
            # Upsert Elo record (idempotent on team+match)
            session.execute(
                text("""
                    INSERT INTO elo_ratings (
                        team_id, match_id, rating_date,
                        elo_before, elo_after,
                        opponent_id, match_result, k_factor,
                        source_name
                    ) VALUES (
                        :tid, :mid, :dt,
                        :eb, :ea,
                        :oid, :res, :k,
                        'derived'
                    )
                    ON CONFLICT (team_id, match_id) DO UPDATE SET
                        elo_before   = EXCLUDED.elo_before,
                        elo_after    = EXCLUDED.elo_after,
                        match_result = EXCLUDED.match_result
                """),
                {
                    "tid": team_id, "mid": match_id, "dt": match_date,
                    "eb": elo_before, "ea": elo_after,
                    "oid": opp_id, "res": result, "k": k,
                },
            )
            # Update in-memory state
            self._elo_state[team_id] = elo_after

        # Refresh materialised view (deferred — caller should REFRESH after full run)

    def _get_team_elo(self, session: Session, team_id: int) -> float:
        """Return current Elo for a team, initialising to STARTING_ELO if unseen."""
        if team_id in self._elo_state:
            return self._elo_state[team_id]

        row = session.execute(
            text("SELECT elo_after FROM elo_ratings WHERE team_id = :tid ORDER BY rating_date DESC, id DESC LIMIT 1"),
            {"tid": team_id},
        ).fetchone()

        elo = float(row[0]) if row else STARTING_ELO
        self._elo_state[team_id] = elo
        return elo

    @staticmethod
    def _k_factor(tournament: str) -> float:
        for key, k in K_FACTORS.items():
            if key.lower() in tournament.lower():
                return k
        return K_FACTORS["default"]

    @staticmethod
    def _goal_diff_multiplier(goal_diff: int) -> float:
        """
        FIFA-style goal-difference multiplier:
          0-1 goals: 1.0
          2 goals:   1.5
          3 goals:   1.75
          4+ goals:  1.75 + (N - 3) * 0.25  (capped at 2.5)
        """
        if goal_diff <= 1:
            return 1.0
        elif goal_diff == 2:
            return 1.5
        else:
            return min(1.75 + (goal_diff - 3) * 0.25, 2.5)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _ensure_team(self, session: Session, name: str) -> int:
        """Get or create a team record by name. Returns team.id."""
        row = session.execute(
            text("SELECT id FROM teams WHERE name = :n LIMIT 1"),
            {"n": name},
        ).fetchone()

        if row:
            return row[0]

        # Auto-generate a country_code stub (will be enriched later)
        code = self._name_to_code(name, session)

        result = session.execute(
            text("""
                INSERT INTO teams (name, country_code, source_name)
                VALUES (:n, :c, 'historical_results')
                ON CONFLICT (country_code) DO UPDATE SET name = EXCLUDED.name
                RETURNING id
            """),
            {"n": name, "c": code},
        )
        return result.fetchone()[0]

    def _name_to_code(self, name: str, session: Session) -> str:
        """
        Generate a unique 3-char code from team name.
        Truncates to 3 uppercase letters; appends suffix if collision.
        """
        base = "".join(c for c in name.upper() if c.isalpha())[:3].ljust(3, "X")
        candidate = base
        suffix = 1
        while session.execute(
            text("SELECT 1 FROM teams WHERE country_code = :c"),
            {"c": candidate},
        ).fetchone():
            candidate = base[:2] + str(suffix)
            suffix += 1
        return candidate

    def _make_source_id(self, record: dict[str, Any]) -> str:
        """Deterministic source_id: date_hometeam_awayteam (normalised)."""
        home = record["home_team"].replace(" ", "_").lower()
        away = record["away_team"].replace(" ", "_").lower()
        dt   = str(record["match_date"])
        return f"{dt}_{home}_vs_{away}"

    def _resolve_stage(self, tournament: str) -> str:
        t = tournament.lower()
        for keyword, stage in STAGE_MAP.items():
            if keyword in t:
                return stage
        if "cup" in t or "championship" in t or "nations" in t:
            return "other"
        return "friendly"

    # ------------------------------------------------------------------
    # Post-run: refresh materialised view
    # ------------------------------------------------------------------

    def refresh_elo_view(self) -> None:
        """Call after a full backfill to refresh team_current_elo."""
        if self.dry_run:
            return
        with self.session() as s:
            s.execute(text("REFRESH MATERIALIZED VIEW CONCURRENTLY team_current_elo"))
            self.logger.info("Refreshed team_current_elo materialised view")
