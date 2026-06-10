"""Initial schema — all tables

Revision ID: 0001_initial_schema
Revises: —
Create Date: 2025-01-01 00:00:00.000000

This migration is intentionally a no-op in the ORM autogenerate sense.
The canonical source of truth for the initial schema is schema.sql.
For production bootstrapping, run schema.sql directly against a fresh DB.
For Alembic to track future changes, this revision marks the baseline.
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """
    Baseline migration — schema.sql has already been applied.
    Alembic tracks all future deltas from this point.

    To apply from scratch via Alembic (instead of schema.sql):
        alembic upgrade head
    This runs all upgrade() functions in order.

    The full DDL is maintained in schema.sql for readability and
    can be used to initialise fresh environments via:
        psql -d football_oracle -f database/schema.sql
    """
    pass


def downgrade() -> None:
    """
    Drop all tables in reverse dependency order.
    WARNING: destructive — only use in development.
    """
    op.drop_table("data_quality_log")
    op.drop_table("model_performance")
    op.drop_table("simulations")
    op.drop_table("predictions")
    op.drop_table("squad_availability")
    op.drop_table("fatigue")
    op.drop_table("player_form")
    op.drop_table("team_form")
    op.drop_table("elo_ratings")
    op.drop_table("shots")
    op.drop_table("events")
    op.drop_table("matches")
    op.drop_table("players")
    op.drop_table("teams")
    op.drop_table("confederations")

    # Drop ENUMs
    for enum_name in [
        "match_stage", "match_status", "prediction_outcome",
        "body_part", "shot_type", "play_pattern",
        "data_source", "validation_status",
    ]:
        op.execute(f"DROP TYPE IF EXISTS {enum_name} CASCADE")
