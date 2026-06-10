"""
Football Oracle AI — Feature Engineering Base
Module 3: Feature Engineering

Provides:
  - BaseFeatureEngine: abstract base all feature pipelines inherit from
  - FeatureResult: typed container for computed features + metadata
  - Shared DB session management (reuses ingestion layer's factory)
  - Normalisation utilities (min-max, z-score, 0-100 sigmoid scaling)
  - Feature snapshot serialisation for prediction reproducibility
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Generator

import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
logging.basicConfig(format=LOG_FORMAT, level=logging.INFO)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"football_oracle.features.{name}")


# ---------------------------------------------------------------------------
# DB connection (mirrors ingestion layer)
# ---------------------------------------------------------------------------

def get_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise EnvironmentError("DATABASE_URL environment variable is not set.")
    return url


def make_session_factory() -> sessionmaker:
    from sqlalchemy.pool import NullPool
    engine = create_engine(
        get_database_url(),
        poolclass=NullPool,   # fresh connection per session — avoids timeout in long pipelines
    )
    return sessionmaker(bind=engine, expire_on_commit=False)


# ---------------------------------------------------------------------------
# Feature result container
# ---------------------------------------------------------------------------

@dataclass
class FeatureResult:
    """
    Container for a single computed feature set.
    Carries both the feature values and metadata needed for
    prediction reproducibility (stored in predictions.feature_snapshot).
    """
    entity_type:  str                      # 'team' | 'player' | 'match' | 'shot'
    entity_id:    int
    as_of_date:   date
    features:     dict[str, Any]           # feature_name → value
    metadata:     dict[str, Any] = field(default_factory=dict)
    computed_at:  datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_snapshot(self) -> dict:
        """Serialise for storage in predictions.feature_snapshot (JSONB)."""
        return {
            "entity_type": self.entity_type,
            "entity_id":   self.entity_id,
            "as_of_date":  self.as_of_date.isoformat(),
            "computed_at": self.computed_at.isoformat(),
            "features":    {k: _json_safe(v) for k, v in self.features.items()},
            "metadata":    self.metadata,
        }

    def to_vector(self, feature_names: list[str]) -> np.ndarray:
        """Return a numpy array of feature values in the specified order."""
        return np.array([
            float(self.features.get(name, 0.0) or 0.0)
            for name in feature_names
        ], dtype=np.float32)


def _json_safe(val: Any) -> Any:
    """Convert numpy types to Python natives for JSON serialisation."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    return val


# ---------------------------------------------------------------------------
# Normalisation utilities
# ---------------------------------------------------------------------------

def minmax_scale(value: float, min_val: float, max_val: float) -> float:
    """Scale value to [0, 1] using known min/max bounds."""
    if max_val == min_val:
        return 0.5
    return float(np.clip((value - min_val) / (max_val - min_val), 0.0, 1.0))


def to_index_100(value: float, min_val: float, max_val: float) -> float:
    """Scale value to [0, 100] range, rounded to 2dp."""
    return round(minmax_scale(value, min_val, max_val) * 100.0, 2)


def sigmoid_scale(value: float, centre: float = 0.0, steepness: float = 1.0) -> float:
    """Sigmoid normalisation — useful for unbounded scores like Elo."""
    return float(1.0 / (1.0 + np.exp(-steepness * (value - centre))))


def z_score(value: float, mean: float, std: float) -> float:
    """Standard z-score normalisation."""
    if std == 0:
        return 0.0
    return float((value - mean) / std)


def ewm_mean(values: list[float], alpha: float = 0.3) -> float:
    """
    Exponentially weighted mean — gives more weight to recent values.
    alpha: smoothing factor (higher = more weight to recent obs)
    """
    if not values:
        return 0.0
    result = values[0]
    for v in values[1:]:
        result = alpha * v + (1 - alpha) * result
    return float(result)


# ---------------------------------------------------------------------------
# Abstract base engine
# ---------------------------------------------------------------------------

class BaseFeatureEngine(ABC):
    """
    Abstract base for all feature engineering pipelines.

    Subclasses implement:
        compute(entity_id, as_of_date, **kwargs) → FeatureResult
        compute_all(as_of_date, **kwargs)        → list[FeatureResult]
        write_to_db(result)                      → None  (persist computed features)
    """

    engine_name: str   # used in logging

    def __init__(self) -> None:
        self.logger          = get_logger(self.__class__.__name__)
        self._session_factory: sessionmaker | None = None

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def _get_factory(self) -> sessionmaker:
        if self._session_factory is None:
            self._session_factory = make_session_factory()
        return self._session_factory

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        factory = self._get_factory()
        s = factory()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def compute(self, entity_id: int, as_of_date: date, **kwargs) -> FeatureResult:
        """Compute features for a single entity as of a given date."""
        ...

    @abstractmethod
    def compute_all(self, as_of_date: date, **kwargs) -> list[FeatureResult]:
        """Compute features for all relevant entities and persist to DB."""
        ...

    @abstractmethod
    def write_to_db(self, session: Session, result: FeatureResult) -> None:
        """Persist a FeatureResult into the appropriate DB table."""
        ...

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _fetch_one(self, session: Session, query: str, params: dict) -> Any:
        row = session.execute(text(query), params).fetchone()
        return row

    def _fetch_all(self, session: Session, query: str, params: dict | None = None) -> list:
        return session.execute(text(query), params or {}).fetchall()

    def run(self, as_of_date: date | None = None, **kwargs) -> list[FeatureResult]:
        """
        Convenience method: compute all features for today (or given date)
        and persist them to the database.
        """
        target_date = as_of_date or date.today()
        self.logger.info(
            "Running %s as_of=%s", self.__class__.__name__, target_date
        )
        results = self.compute_all(target_date, **kwargs)
        self.logger.info(
            "%s complete: computed %d feature sets", self.__class__.__name__, len(results)
        )
        return results
