"""
Football Oracle AI — Ingestion Pipeline Orchestrator
Module 2: Data Ingestion

Coordinates all four loaders in the correct dependency order:
  1. FixturesLoader   — historical results + Elo backfill (foundation)
  2. StatsBombLoader  — shot events (requires matches in DB)
  3. FBrefLoader      — player stats (requires players + matches in DB)
  4. ClubEloLoader    — optional club Elo (independent)

Supports:
  - Full historical backfill (first run)
  - Daily incremental updates
  - Dry-run mode (no DB writes)
  - Per-loader enable/disable flags
  - Structured summary report after each run
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

from ingestion.base_loader import IngestionStats, get_logger
from ingestion.clubelo_loader import ClubEloLoader
from ingestion.fbref_loader import FBrefLoader
from ingestion.fixtures_loader import FixturesLoader
from ingestion.statsbomb_loader import StatsBombLoader

logger = get_logger("pipeline")


# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """
    Controls which loaders run and in what mode.
    Loaded from environment variables with sensible defaults.
    """
    # Loader toggles
    run_fixtures:    bool = True
    run_statsbomb:   bool = True
    run_fbref:       bool = True
    run_clubelo:     bool = False    # optional; off by default

    # Mode
    dry_run:         bool = False
    incremental:     bool = True     # False = full backfill
    from_date:       date | None = None   # override incremental lookback

    # Batch sizes
    batch_size_fixtures:  int = 500
    batch_size_statsbomb: int = 200
    batch_size_fbref:     int = 500

    # Elo
    recalculate_elo: bool = True

    # ClubElo teams (only relevant if run_clubelo=True)
    clubelo_teams: list[str] = field(default_factory=list)

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Build config from environment variables."""
        def env_bool(key: str, default: bool) -> bool:
            val = os.environ.get(key, "").lower()
            return {"true": True, "false": False}.get(val, default)

        def env_int(key: str, default: int) -> int:
            try:
                return int(os.environ.get(key, default))
            except (ValueError, TypeError):
                return default

        from_date_str = os.environ.get("PIPELINE_FROM_DATE")
        from_date = None
        if from_date_str:
            try:
                from_date = date.fromisoformat(from_date_str)
            except ValueError:
                logger.warning("Invalid PIPELINE_FROM_DATE: %s — ignoring", from_date_str)

        clubelo_teams_str = os.environ.get("CLUBELO_TEAMS", "")
        clubelo_teams = [t.strip() for t in clubelo_teams_str.split(",") if t.strip()]

        return cls(
            run_fixtures    = env_bool("RUN_FIXTURES",    True),
            run_statsbomb   = env_bool("RUN_STATSBOMB",   True),
            run_fbref       = env_bool("RUN_FBREF",       True),
            run_clubelo     = env_bool("RUN_CLUBELO",     False),
            dry_run         = env_bool("DRY_RUN",         False),
            incremental     = env_bool("INCREMENTAL",     True),
            from_date       = from_date,
            batch_size_fixtures  = env_int("BATCH_FIXTURES",  500),
            batch_size_statsbomb = env_int("BATCH_STATSBOMB", 200),
            batch_size_fbref     = env_int("BATCH_FBREF",     500),
            recalculate_elo      = env_bool("RECALCULATE_ELO", True),
            clubelo_teams        = clubelo_teams,
        )


# ---------------------------------------------------------------------------
# Pipeline run report
# ---------------------------------------------------------------------------

@dataclass
class PipelineReport:
    started_at:  datetime
    finished_at: datetime | None = None
    config:      dict = field(default_factory=dict)
    loader_stats: list[dict] = field(default_factory=list)
    errors:       list[str]  = field(default_factory=list)
    success:      bool       = True

    @property
    def duration_seconds(self) -> float | None:
        if self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None

    def add_stats(self, stats: IngestionStats) -> None:
        self.loader_stats.append({
            "source":   stats.source_name,
            "entity":   stats.entity_type,
            "fetched":  stats.records_fetched,
            "inserted": stats.records_inserted,
            "updated":  stats.records_updated,
            "skipped":  stats.records_skipped,
            "invalid":  stats.records_invalid,
            "dupes":    stats.duplicates_detected,
            "status":   stats.validation_status,
            "duration": stats.duration_seconds,
        })

    def to_json(self) -> str:
        return json.dumps(
            {
                "started_at":    self.started_at.isoformat(),
                "finished_at":   self.finished_at.isoformat() if self.finished_at else None,
                "duration_s":    self.duration_seconds,
                "success":       self.success,
                "config":        self.config,
                "loader_stats":  self.loader_stats,
                "errors":        self.errors,
            },
            indent=2,
        )

    def log_summary(self) -> None:
        logger.info("=" * 70)
        logger.info("PIPELINE COMPLETE | duration=%.1fs success=%s", self.duration_seconds or 0, self.success)
        for s in self.loader_stats:
            logger.info(
                "  %-20s | fetched=%-6d inserted=%-6d updated=%-6d invalid=%-4d status=%s",
                f"{s['source']}/{s['entity']}",
                s["fetched"], s["inserted"], s["updated"], s["invalid"], s["status"],
            )
        if self.errors:
            logger.error("Pipeline errors:")
            for e in self.errors:
                logger.error("  %s", e)
        logger.info("=" * 70)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class IngestionPipeline:
    """
    Orchestrates the full Football Oracle ingestion pipeline.

    Typical usage:
        # Daily incremental run (default)
        pipeline = IngestionPipeline(PipelineConfig.from_env())
        report = pipeline.run()

        # Full historical backfill
        config = PipelineConfig(incremental=False, recalculate_elo=True)
        pipeline = IngestionPipeline(config)
        report = pipeline.run()
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig.from_env()

    def run(self) -> PipelineReport:
        cfg = self.config
        started_at = datetime.now(timezone.utc)

        logger.info("=" * 70)
        logger.info(
            "PIPELINE START | dry_run=%s incremental=%s from_date=%s",
            cfg.dry_run, cfg.incremental, cfg.from_date,
        )

        report = PipelineReport(
            started_at=started_at,
            config={
                "dry_run":     cfg.dry_run,
                "incremental": cfg.incremental,
                "from_date":   str(cfg.from_date) if cfg.from_date else None,
            },
        )

        # ------------------------------------------------------------------
        # Step 1: Historical results + Elo backfill
        # ------------------------------------------------------------------
        if cfg.run_fixtures:
            logger.info("[1/4] Running FixturesLoader")
            try:
                from_date = self._resolve_from_date(cfg, "historical_results", "match")
                loader = FixturesLoader(
                    recalculate_elo=cfg.recalculate_elo,
                    dry_run=cfg.dry_run,
                    batch_size=cfg.batch_size_fixtures,
                    from_date=from_date,
                )
                stats = loader.run()
                report.add_stats(stats)

                # Refresh Elo materialised view after fixtures run
                if not cfg.dry_run:
                    loader.refresh_elo_view()

            except Exception as e:
                msg = f"FixturesLoader failed: {e}"
                logger.exception(msg)
                report.errors.append(msg)
                report.success = False
        else:
            logger.info("[1/4] FixturesLoader skipped (run_fixtures=False)")

        # ------------------------------------------------------------------
        # Step 2: StatsBomb shot events
        # ------------------------------------------------------------------
        if cfg.run_statsbomb:
            logger.info("[2/4] Running StatsBombLoader")
            try:
                loader = StatsBombLoader(
                    dry_run=cfg.dry_run,
                    batch_size=cfg.batch_size_statsbomb,
                )
                stats = loader.run()
                report.add_stats(stats)
            except ImportError as e:
                logger.warning("StatsBombLoader skipped — library not installed: %s", e)
                report.errors.append(f"StatsBombLoader skipped: {e}")
            except Exception as e:
                msg = f"StatsBombLoader failed: {e}"
                logger.exception(msg)
                report.errors.append(msg)
                # Non-fatal: continue pipeline
        else:
            logger.info("[2/4] StatsBombLoader skipped (run_statsbomb=False)")

        # ------------------------------------------------------------------
        # Step 3: FBref player stats
        # ------------------------------------------------------------------
        if cfg.run_fbref:
            logger.info("[3/4] Running FBrefLoader")
            try:
                from_date = self._resolve_from_date(cfg, "fbref", "player_match_stats")
                loader = FBrefLoader(
                    dry_run=cfg.dry_run,
                    batch_size=cfg.batch_size_fbref,
                    from_date=from_date,
                )
                stats = loader.run()
                report.add_stats(stats)
            except ImportError as e:
                logger.warning("FBrefLoader skipped — library not installed: %s", e)
                report.errors.append(f"FBrefLoader skipped: {e}")
            except Exception as e:
                msg = f"FBrefLoader failed: {e}"
                logger.exception(msg)
                report.errors.append(msg)
        else:
            logger.info("[3/4] FBrefLoader skipped (run_fbref=False)")

        # ------------------------------------------------------------------
        # Step 4: ClubElo (optional)
        # ------------------------------------------------------------------
        if cfg.run_clubelo:
            logger.info("[4/4] Running ClubEloLoader")
            try:
                loader = ClubEloLoader(
                    team_names=cfg.clubelo_teams,
                    dry_run=cfg.dry_run,
                )
                stats = loader.run()
                report.add_stats(stats)
            except Exception as e:
                msg = f"ClubEloLoader failed: {e}"
                logger.exception(msg)
                report.errors.append(msg)
        else:
            logger.info("[4/4] ClubEloLoader skipped (run_clubelo=False)")

        # ------------------------------------------------------------------
        # Finalise
        # ------------------------------------------------------------------
        report.finished_at = datetime.now(timezone.utc)
        report.log_summary()

        return report

    # ------------------------------------------------------------------
    # Incremental date resolution
    # ------------------------------------------------------------------

    def _resolve_from_date(
        self,
        cfg: PipelineConfig,
        source_name: str,
        entity_type: str,
    ) -> date | None:
        """
        Determine the from_date for incremental runs.
        Priority:
          1. Explicit config override
          2. Last successful ingestion date from data_quality_log (- 3 days overlap)
          3. None (full load)
        """
        if not cfg.incremental:
            return None

        if cfg.from_date:
            return cfg.from_date

        # Query last successful run date from quality log
        try:
            from ingestion.base_loader import make_session_factory
            factory = make_session_factory()
            session = factory()
            try:
                from sqlalchemy import text
                row = session.execute(
                    text("""
                        SELECT MAX(run_at)::date
                        FROM data_quality_log
                        WHERE source_name = :src
                          AND entity_type = :ent
                          AND validation_status IN ('valid', 'warning')
                    """),
                    {"src": source_name, "ent": entity_type},
                ).fetchone()

                if row and row[0]:
                    # Overlap by 3 days to catch late-arriving data
                    return row[0] - timedelta(days=3)
            finally:
                session.close()
        except Exception as e:
            logger.warning("Could not determine last ingestion date for %s/%s: %s", source_name, entity_type, e)

        return None


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Run the ingestion pipeline from the command line.

    Environment variables:
        DATABASE_URL         required
        DRY_RUN              true/false (default: false)
        INCREMENTAL          true/false (default: true)
        PIPELINE_FROM_DATE   YYYY-MM-DD (optional override)
        RUN_FIXTURES         true/false (default: true)
        RUN_STATSBOMB        true/false (default: true)
        RUN_FBREF            true/false (default: true)
        RUN_CLUBELO          true/false (default: false)
        RECALCULATE_ELO      true/false (default: true)

    Example (full backfill):
        INCREMENTAL=false python -m ingestion.pipeline

    Example (daily incremental):
        python -m ingestion.pipeline
    """
    config = PipelineConfig.from_env()
    pipeline = IngestionPipeline(config)
    report = pipeline.run()

    # Write JSON report to stdout for CI/scheduler consumption
    print(report.to_json())

    # Exit code 1 if pipeline had critical failures
    if not report.success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
