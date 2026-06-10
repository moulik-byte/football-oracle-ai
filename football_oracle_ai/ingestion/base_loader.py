"""
Football Oracle AI — Base Loader
Module 2: Data Ingestion

Provides the abstract base class that all four loaders inherit from.
Implements:
  - Source tracking
  - Validation framework
  - Duplicate detection
  - Incremental update support
  - Data quality reporting (writes to data_quality_log)
  - Structured logging
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Generator, Generic, Iterator, TypeVar

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
logging.basicConfig(format=LOG_FORMAT, level=logging.INFO)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"football_oracle.ingestion.{name}")


# ---------------------------------------------------------------------------
# Database connection
# ---------------------------------------------------------------------------

def get_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise EnvironmentError(
            "DATABASE_URL environment variable is not set. "
            "Example: postgresql://user:password@localhost:5432/football_oracle"
        )
    return url


def make_session_factory() -> sessionmaker:
    engine = create_engine(
        get_database_url(),
        pool_pre_ping=True,          # verify connection before use
        pool_size=5,
        max_overflow=10,
    )
    return sessionmaker(bind=engine, expire_on_commit=False)


# ---------------------------------------------------------------------------
# Ingestion result tracking
# ---------------------------------------------------------------------------

@dataclass
class IngestionStats:
    """Counts accumulated during a single loader run."""
    source_name:        str
    entity_type:        str
    started_at:         datetime  = field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at:        datetime | None = None

    records_fetched:    int = 0
    records_inserted:   int = 0
    records_updated:    int = 0
    records_skipped:    int = 0
    records_invalid:    int = 0
    duplicates_detected: int = 0
    errors:             list[dict] = field(default_factory=list)

    def finish(self) -> None:
        self.finished_at = datetime.now(timezone.utc)

    @property
    def duration_seconds(self) -> float | None:
        if self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None

    @property
    def validation_status(self) -> str:
        if self.records_invalid > 0 or self.errors:
            return "warning" if self.records_inserted + self.records_updated > 0 else "invalid"
        return "valid"

    def add_error(self, context: str, error: Exception | str) -> None:
        self.errors.append({
            "context": context,
            "error": str(error),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    def log_summary(self, logger: logging.Logger) -> None:
        logger.info(
            "Ingestion complete | source=%s entity=%s | "
            "fetched=%d inserted=%d updated=%d skipped=%d invalid=%d dupes=%d | "
            "duration=%.1fs status=%s",
            self.source_name, self.entity_type,
            self.records_fetched, self.records_inserted, self.records_updated,
            self.records_skipped, self.records_invalid, self.duplicates_detected,
            self.duration_seconds or 0,
            self.validation_status,
        )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    is_valid:   bool
    warnings:   list[str] = field(default_factory=list)
    errors:     list[str] = field(default_factory=list)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.is_valid = False


class ValidationError(Exception):
    """Raised when a record fails hard validation and must be skipped."""
    pass


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------

def make_content_hash(data: dict, fields: list[str]) -> str:
    """
    Produce a deterministic SHA-256 hash from selected fields.
    Used to detect duplicate records regardless of source_id changes.
    """
    payload = {k: str(data.get(k, "")) for k in sorted(fields)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Abstract Base Loader
# ---------------------------------------------------------------------------

T = TypeVar("T")


class BaseLoader(ABC):
    """
    Abstract base for all Football Oracle ingestion loaders.

    Subclasses must implement:
        - source_name: str
        - entity_type: str
        - fetch_raw()      → yields raw records from the source
        - validate(record) → returns ValidationResult
        - upsert(session, record, stats) → inserts or updates DB row

    The run() method orchestrates the full pipeline with error handling,
    stats tracking, and quality log writing.
    """

    source_name: str   # must match data_source ENUM in schema
    entity_type: str   # e.g. 'match', 'player', 'shot'

    def __init__(self, *, dry_run: bool = False, batch_size: int = 500) -> None:
        self.dry_run    = dry_run
        self.batch_size = batch_size
        self.logger     = get_logger(self.__class__.__name__)
        self._session_factory: sessionmaker | None = None

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def _get_session_factory(self) -> sessionmaker:
        if self._session_factory is None:
            self._session_factory = make_session_factory()
        return self._session_factory

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        factory = self._get_session_factory()
        s = factory()
        try:
            yield s
            if not self.dry_run:
                s.commit()
            else:
                self.logger.info("[DRY RUN] Rolling back — no changes written.")
                s.rollback()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fetch_raw(self) -> Iterator[dict[str, Any]]:
        """
        Yield raw records from the data source.
        Each record is an unvalidated dict.
        Implementations should handle network errors gracefully and yield
        what they can.
        """
        ...

    @abstractmethod
    def validate(self, record: dict[str, Any]) -> ValidationResult:
        """
        Validate a single raw record.
        Return ValidationResult with is_valid=False to skip the record.
        Raise ValidationError for hard failures.
        """
        ...

    @abstractmethod
    def upsert(self, session: Session, record: dict[str, Any], stats: IngestionStats) -> None:
        """
        Insert or update the validated record in the database.
        Must increment stats.records_inserted or stats.records_updated.
        Must increment stats.duplicates_detected for true duplicates.
        """
        ...

    # ------------------------------------------------------------------
    # Incremental support (optional override)
    # ------------------------------------------------------------------

    def get_last_ingested(self, session: Session) -> datetime | None:
        """
        Return the timestamp of the most recent successful ingestion for
        this source/entity. Used for incremental updates.
        Override if the loader needs custom logic.
        """
        row = session.execute(
            text("""
                SELECT MAX(run_at)
                FROM data_quality_log
                WHERE source_name = :src
                  AND entity_type = :ent
                  AND validation_status IN ('valid', 'warning')
            """),
            {"src": self.source_name, "ent": self.entity_type},
        ).fetchone()
        return row[0] if row and row[0] else None

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def run(self) -> IngestionStats:
        """
        Execute the full ingestion pipeline:
          1. fetch_raw()
          2. validate() each record
          3. upsert() each valid record in batches
          4. Write DataQualityLog entry
        """
        stats = IngestionStats(
            source_name=self.source_name,
            entity_type=self.entity_type,
        )

        self.logger.info(
            "Starting ingestion | source=%s entity=%s dry_run=%s",
            self.source_name, self.entity_type, self.dry_run,
        )

        batch: list[dict[str, Any]] = []

        try:
            for raw_record in self.fetch_raw():
                stats.records_fetched += 1

                # --- validate ---
                try:
                    result = self.validate(raw_record)
                except ValidationError as e:
                    stats.records_invalid += 1
                    stats.add_error(f"record #{stats.records_fetched}", e)
                    self.logger.debug("Hard validation failure: %s", e)
                    continue

                if not result.is_valid:
                    stats.records_invalid += 1
                    if result.errors:
                        self.logger.debug("Skipping invalid record: %s", result.errors)
                    continue

                if result.warnings:
                    for w in result.warnings:
                        self.logger.debug("Validation warning: %s", w)

                batch.append(raw_record)

                # --- flush batch ---
                if len(batch) >= self.batch_size:
                    self._flush_batch(batch, stats)
                    batch = []

            # flush remainder
            if batch:
                self._flush_batch(batch, stats)

        except Exception as e:
            stats.add_error("fetch_raw", e)
            self.logger.exception("Fatal error during ingestion: %s", e)

        finally:
            stats.finish()
            stats.log_summary(self.logger)
            self._write_quality_log(stats)

        return stats

    def _flush_batch(self, batch: list[dict], stats: IngestionStats) -> None:
        try:
            with self.session() as s:
                for record in batch:
                    try:
                        self.upsert(s, record, stats)
                    except Exception as e:
                        stats.records_invalid += 1
                        stats.add_error("upsert", e)
                        self.logger.warning("Upsert failed for record: %s", e)
        except Exception as e:
            stats.add_error("batch_flush", e)
            self.logger.error("Batch flush failed: %s", e)

    def _write_quality_log(self, stats: IngestionStats) -> None:
        """Persist ingestion stats to data_quality_log table."""
        if self.dry_run:
            return
        try:
            with self.session() as s:
                s.execute(
                    text("""
                        INSERT INTO data_quality_log (
                            source_name, entity_type, run_at,
                            records_fetched, records_inserted, records_updated,
                            records_skipped, records_invalid, duplicates_detected,
                            validation_status, error_details, notes
                        ) VALUES (
                            :source_name, :entity_type, :run_at,
                            :fetched, :inserted, :updated,
                            :skipped, :invalid, :dupes,
                            :status, :errors, :notes
                        )
                    """),
                    {
                        "source_name":  self.source_name,
                        "entity_type":  self.entity_type,
                        "run_at":       stats.started_at,
                        "fetched":      stats.records_fetched,
                        "inserted":     stats.records_inserted,
                        "updated":      stats.records_updated,
                        "skipped":      stats.records_skipped,
                        "invalid":      stats.records_invalid,
                        "dupes":        stats.duplicates_detected,
                        "status":       stats.validation_status,
                        "errors":       json.dumps(stats.errors) if stats.errors else None,
                        "notes":        f"duration={stats.duration_seconds:.1f}s",
                    },
                )
        except Exception as e:
            self.logger.error("Failed to write data quality log: %s", e)
