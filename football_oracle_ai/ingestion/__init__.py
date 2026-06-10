"""
Football Oracle AI — Ingestion Package
Module 2: Data Ingestion

Public API:
    from ingestion import IngestionPipeline, PipelineConfig
    from ingestion import FixturesLoader, StatsBombLoader, FBrefLoader, ClubEloLoader
    from ingestion import IngestionStats, PipelineReport
"""

from ingestion.base_loader import BaseLoader, IngestionStats, ValidationResult
from ingestion.clubelo_loader import ClubEloLoader
from ingestion.fbref_loader import FBrefLoader
from ingestion.fixtures_loader import FixturesLoader
from ingestion.pipeline import IngestionPipeline, PipelineConfig, PipelineReport
from ingestion.statsbomb_loader import StatsBombLoader

__all__ = [
    # Base
    "BaseLoader",
    "IngestionStats",
    "ValidationResult",
    # Loaders
    "FixturesLoader",
    "StatsBombLoader",
    "FBrefLoader",
    "ClubEloLoader",
    # Pipeline
    "IngestionPipeline",
    "PipelineConfig",
    "PipelineReport",
]
