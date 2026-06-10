"""
Football Oracle AI — Database Initialisation
Module 7: Containerisation

Run once after first `docker compose up`:
    docker compose exec api python -m database.init_db

What this does:
  1. Tests the database connection
  2. Verifies all expected tables exist (schema.sql was applied by Docker)
  3. Refreshes the team_current_elo materialised view
  4. Reports table row counts

This is NOT a migration runner — Alembic handles migrations.
This is a post-startup health check and setup validator.
"""

from __future__ import annotations

import os
import sys

from sqlalchemy import create_engine, inspect, text


EXPECTED_TABLES = [
    "confederations", "teams", "players", "matches", "events", "shots",
    "elo_ratings", "team_form", "player_form", "fatigue",
    "squad_availability", "predictions", "simulations",
    "data_quality_log", "model_performance",
]


def main() -> None:
    url = os.environ.get("DATABASE_URL")
    if not url:
        print("❌ DATABASE_URL not set", file=sys.stderr)
        sys.exit(1)

    print(f"Connecting to database…")
    try:
        engine = create_engine(url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("✅ Database connection OK")
    except Exception as e:
        print(f"❌ Cannot connect to database: {e}", file=sys.stderr)
        sys.exit(1)

    # Verify tables
    inspector = inspect(engine)
    existing  = set(inspector.get_table_names())
    missing   = [t for t in EXPECTED_TABLES if t not in existing]

    if missing:
        print(f"❌ Missing tables: {missing}", file=sys.stderr)
        print("   Run: docker compose exec db psql -U oracle -d football_oracle -f /docker-entrypoint-initdb.d/01_schema.sql")
        sys.exit(1)

    print(f"✅ All {len(EXPECTED_TABLES)} tables present")

    # Row counts
    with engine.connect() as conn:
        print("\nTable row counts:")
        for table in EXPECTED_TABLES:
            count = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            status = "📦" if count > 0 else "○ "
            print(f"  {status} {table:<25} {count:>8,} rows")

        # Refresh materialised view (safe to run even if empty)
        try:
            conn.execute(text("REFRESH MATERIALIZED VIEW team_current_elo"))
            conn.commit()
            print("\n✅ Refreshed team_current_elo materialised view")
        except Exception as e:
            print(f"\n⚠️  Could not refresh materialised view: {e}")

    print("\n✅ Database initialisation complete — Football Oracle AI is ready.")
    print("\nNext steps:")
    print("  1. Download data:  https://github.com/martj42/international_results")
    print("  2. Run ingestion:  docker compose run --rm api python -m ingestion.pipeline")
    print("  3. Train models:   docker compose run --rm api python -m models.xg.xg_model")
    print("                     docker compose run --rm api python -m models.match_prediction.match_model")
    print("  4. Open dashboard: http://localhost:8501")


if __name__ == "__main__":
    main()
