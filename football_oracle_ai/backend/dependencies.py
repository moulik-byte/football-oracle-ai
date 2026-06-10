"""
Football Oracle AI — Backend Dependencies
Module 5: FastAPI Backend

FastAPI dependency injection:
  - get_db()           → yields a SQLAlchemy session per request
  - get_xg_model()     → returns loaded XGModel (singleton)
  - get_match_model()  → returns loaded MatchPredictionModel (singleton)
  - get_feature_pipeline() → returns FeaturePipeline (singleton)

Models are loaded once at startup and held in application state.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Generator

from fastapi import FastAPI, HTTPException
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger("football_oracle.backend")

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def _make_engine():
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise EnvironmentError("DATABASE_URL environment variable is not set.")
    return create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=20)


_engine        = None
_SessionLocal  = None


def _get_session_factory() -> sessionmaker:
    global _engine, _SessionLocal
    if _SessionLocal is None:
        _engine       = _make_engine()
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _SessionLocal


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: yields a DB session, auto-commits on success."""
    factory = _get_session_factory()
    db = factory()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Model state (loaded at startup)
# ---------------------------------------------------------------------------

class ModelState:
    """Singleton container for all loaded ML models."""

    xg_model:      Any = None
    match_model:   Any = None
    feature_pipeline: Any = None

    @classmethod
    def load_all(cls) -> None:
        """Load all models from disk. Called once at app startup."""
        try:
            from models.xg.xg_model import XGModel
            m = XGModel()
            if m.load_latest():
                cls.xg_model = m
                logger.info("✅ xG model loaded (version=%s)", m.version)
            else:
                logger.warning("⚠️  xG model not found — /xg endpoint will use fallback")
        except Exception as e:
            logger.error("Failed to load xG model: %s", e)

        try:
            from models.match_prediction.match_model import MatchPredictionModel
            m = MatchPredictionModel()
            if m.load_latest():
                cls.match_model = m
                logger.info("✅ Match prediction model loaded (version=%s)", m.version)
            else:
                logger.warning("⚠️  Match model not found — /predict will use Elo fallback")
        except Exception as e:
            logger.error("Failed to load match model: %s", e)

        try:
            from features.pipeline import FeaturePipeline
            cls.feature_pipeline = FeaturePipeline()
            logger.info("✅ Feature pipeline initialised")
        except Exception as e:
            logger.error("Failed to init feature pipeline: %s", e)

    @classmethod
    def is_ready(cls) -> bool:
        return cls.feature_pipeline is not None


# ---------------------------------------------------------------------------
# FastAPI lifespan (replaces deprecated startup/shutdown events)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, release on shutdown."""
    logger.info("Football Oracle API starting up...")
    import backend.model_loader as ml
    if ml.load():
        logger.info("✅ Match prediction model loaded")
    else:
        logger.warning("⚠️  Match model not found — Elo fallback active")
    logger.info("✅ Football Oracle API ready")
    yield
    logger.info("Football Oracle API shutting down")


# ---------------------------------------------------------------------------
# Dependency getters
# ---------------------------------------------------------------------------

def get_match_model():
    if ModelState.match_model is None:
        raise HTTPException(
            status_code=503,
            detail="Match prediction model is not loaded. Run training pipeline first."
        )
    return ModelState.match_model


def get_xg_model():
    if ModelState.xg_model is None:
        raise HTTPException(
            status_code=503,
            detail="xG model is not loaded. Run training pipeline first."
        )
    return ModelState.xg_model


def get_feature_pipeline():
    if ModelState.feature_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Feature pipeline not initialised."
        )
    return ModelState.feature_pipeline


# ---------------------------------------------------------------------------
# Shared DB helpers
# ---------------------------------------------------------------------------

def fetch_team(db: Session, team_id: int) -> dict:
    """Fetch team name and country_code by id. Raises 404 if not found."""
    row = db.execute(
        text("SELECT id, name, country_code FROM teams WHERE id = :tid"),
        {"tid": team_id},
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Team {team_id} not found")
    return {"team_id": row[0], "name": row[1], "country_code": row[2]}


def fetch_player(db: Session, player_id: int) -> dict:
    """Fetch player with team info. Raises 404 if not found."""
    row = db.execute(
        text("""
            SELECT p.id, p.name, p.position,
                   t.id, t.name, t.country_code
            FROM players p
            JOIN teams t ON t.id = p.team_id
            WHERE p.id = :pid
        """),
        {"pid": player_id},
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Player {player_id} not found")
    return {
        "player_id": row[0], "name": row[1], "position": row[2],
        "team": {"team_id": row[3], "name": row[4], "country_code": row[5]},
    }
