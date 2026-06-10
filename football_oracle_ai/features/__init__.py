"""
Football Oracle AI — Features Package
Module 3: Feature Engineering

Public API:
    from features import FeaturePipeline, MATCH_FEATURE_NAMES
    from features import EloFeatureEngine, TeamFormEngine, PlayerFormEngine
    from features import FatigueEngine, SquadEngine, XGFeatureEngine
    from features import FeatureResult, XG_ALL_FEATURES, get_xg_feature_names
"""

from features.base import FeatureResult, minmax_scale, to_index_100, ewm_mean
from features.elo import EloFeatureEngine
from features.fatigue import FatigueEngine
from features.form import PlayerFormEngine, TeamFormEngine
from features.pipeline import FeaturePipeline, FeaturePipelineReport, MATCH_FEATURE_NAMES
from features.squad import SquadEngine
from features.xg import XGFeatureEngine, XG_ALL_FEATURES, get_xg_feature_names

__all__ = [
    # Base
    "FeatureResult",
    "minmax_scale",
    "to_index_100",
    "ewm_mean",
    # Engines
    "EloFeatureEngine",
    "TeamFormEngine",
    "PlayerFormEngine",
    "FatigueEngine",
    "SquadEngine",
    "XGFeatureEngine",
    # Pipeline
    "FeaturePipeline",
    "FeaturePipelineReport",
    "MATCH_FEATURE_NAMES",
    # xG
    "XG_ALL_FEATURES",
    "get_xg_feature_names",
]
