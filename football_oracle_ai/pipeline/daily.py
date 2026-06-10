"""
Football Oracle AI — Daily Pipeline Runner
Module 7: Containerisation

Single entrypoint that runs the full daily update cycle:
  1. Ingestion (incremental)
  2. Feature engineering
  3. Re-score shots with current xG model
  4. Refresh Elo materialised view
  5. Log summary

Designed to be called by cron, a systemd timer, or a Docker run:
    docker compose run --rm api python -m pipeline.daily

Schedule recommendation (UTC):
    0 4 * * *   (04:00 UTC daily — after European midnight, before Asian morning)
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import date, datetime, timezone

logging.basicConfig(
    format  = "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    level   = logging.INFO,
)
logger = logging.getLogger("football_oracle.daily_pipeline")


def run() -> bool:
    """
    Execute all pipeline steps.
    Returns True if all critical steps succeeded.
    """
    started_at = datetime.now(timezone.utc)
    success    = True

    logger.info("=" * 70)
    logger.info("DAILY PIPELINE START | %s", started_at.isoformat())
    logger.info("=" * 70)

    # ── Step 1: Ingestion ─────────────────────────────────────────────
    logger.info("[1/4] Running ingestion pipeline (incremental)")
    try:
        from ingestion.pipeline import IngestionPipeline, PipelineConfig
        config   = PipelineConfig.from_env()
        pipeline = IngestionPipeline(config)
        report   = pipeline.run()

        if not report.success:
            logger.error("Ingestion pipeline had failures: %s", report.errors)
            success = False
        else:
            logger.info(
                "Ingestion complete — %d loader runs",
                len(report.loader_stats),
            )
    except Exception as e:
        logger.exception("Ingestion pipeline crashed: %s", e)
        success = False

    # ── Step 2: Feature engineering ───────────────────────────────────
    logger.info("[2/4] Running feature engineering")
    try:
        from features.pipeline import FeaturePipeline
        feat_pipeline = FeaturePipeline()
        feat_report   = feat_pipeline.run(as_of_date=date.today())

        if not feat_report.success:
            logger.warning("Feature pipeline had errors: %s", feat_report.errors)
        else:
            logger.info(
                "Features complete — %s",
                {k: v for k, v in feat_report.results_count.items()},
            )
    except Exception as e:
        logger.exception("Feature pipeline crashed: %s", e)
        # Non-fatal: predictions can still use cached features

    # ── Step 3: Re-score shots with xG model ──────────────────────────
    logger.info("[3/4] Re-scoring shots with xG model")
    try:
        from models.xg.xg_model import XGModel
        xg_model = XGModel()
        if xg_model.load_latest():
            n_scored = xg_model.score_shots()
            logger.info("xG model scored %d shots", n_scored)
        else:
            logger.warning("xG model not found — skipping shot scoring")
    except Exception as e:
        logger.warning("xG shot scoring failed (non-fatal): %s", e)

    # ── Step 4: Refresh materialised view ─────────────────────────────
    logger.info("[4/4] Refreshing Elo materialised view")
    try:
        from sqlalchemy import create_engine, text
        import os
        engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("REFRESH MATERIALIZED VIEW CONCURRENTLY team_current_elo"))
            conn.commit()
        logger.info("Elo view refreshed")
    except Exception as e:
        logger.warning("Elo view refresh failed (non-fatal): %s", e)

    # ── Summary ───────────────────────────────────────────────────────
    elapsed = (datetime.now(timezone.utc) - started_at).total_seconds()
    logger.info("=" * 70)
    logger.info(
        "DAILY PIPELINE COMPLETE | duration=%.1fs | success=%s",
        elapsed, success,
    )
    logger.info("=" * 70)

    return success


if __name__ == "__main__":
    ok = run()
    sys.exit(0 if ok else 1)
