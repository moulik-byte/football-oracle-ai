"""
Football Oracle AI — Models Package
Module 4: Machine Learning Layer

Public API:
    from models import XGModel, MatchPredictionModel
    from models import TournamentSimulator, SimulationConfig, TournamentTeam
    from models import BaseModel, ModelMetrics
    from models import generate_nl_explanation, shap_to_factors
"""

from models.base_model import (
    BaseModel,
    ModelMetrics,
    compute_shap_values,
    generate_nl_explanation,
    shap_to_factors,
    get_logger,
    model_path,
    MODELS_DIR,
)
from models.xg.xg_model import XGModel
from models.match_prediction.match_model import MatchPredictionModel, OUTCOME_TO_INT, INT_TO_OUTCOME
from models.simulation.simulator import (
    TournamentSimulator,
    TournamentTeam,
    SimulationConfig,
    build_simulator_from_db,
)

__all__ = [
    # Base
    "BaseModel",
    "ModelMetrics",
    "compute_shap_values",
    "generate_nl_explanation",
    "shap_to_factors",
    "get_logger",
    "model_path",
    "MODELS_DIR",
    # Models
    "XGModel",
    "MatchPredictionModel",
    "OUTCOME_TO_INT",
    "INT_TO_OUTCOME",
    # Simulation
    "TournamentSimulator",
    "TournamentTeam",
    "SimulationConfig",
    "build_simulator_from_db",
]
