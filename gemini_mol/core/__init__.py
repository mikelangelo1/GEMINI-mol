"""
Core functionality for GEMINI-Mol.

This module contains the main classes and functions for molecular generation,
training, multi-target inhibitor design, and diffusion models.

The three generation-time mechanisms live here:
1. Uncertainty-guided rejection sampling
2. Multi-objective Pareto optimization
3. Multi-target selectivity control
"""

from .diffusion import (
    DiffusionScheduler,
    DiffusionLoss,
    DiffusionDenoiser,
    SinusoidalTimestepEmbedding,
    TimestepConditionedLayerNorm,
    NoisePredictor,
)

from ..modules.uncertainty.quantifier import (
    UncertaintyQuantifier,
    UncertaintyCalibrator,
)
from ..modules.uncertainty.tracker import UncertaintyTracker, estimate_uncertainty
from .multi_objective import (
    ObjectiveWeights,
    ObjectiveEmbedding,
    MultiObjectiveDiffusionSampler,
    is_pareto_optimal,
    compute_pareto_front,
)
from .multi_target_selectivity import (
    ProteinTarget,
    InverseTemperatureController,
    MultiCanonicalEnsemble,
    DualTargetSampler,
    SelectivityAnalyzer,
)
from .generation import (
    GEMINIMolGenerator,
    GenerationConfig,
)

__all__ = [
    # Diffusion components
    "DiffusionScheduler",
    "DiffusionLoss",
    "DiffusionDenoiser",
    "SinusoidalTimestepEmbedding",
    "TimestepConditionedLayerNorm",
    "NoisePredictor",
    # Uncertainty-guided sampling
    "UncertaintyQuantifier",
    "UncertaintyCalibrator",
    "UncertaintyTracker",
    "estimate_uncertainty",
    # Multi-objective optimization
    "ObjectiveWeights",
    "ObjectiveEmbedding",
    "MultiObjectiveDiffusionSampler",
    "is_pareto_optimal",
    "compute_pareto_front",
    # Multi-target selectivity
    "ProteinTarget",
    "InverseTemperatureController",
    "MultiCanonicalEnsemble",
    "DualTargetSampler",
    "SelectivityAnalyzer",
    # Unified generator
    "GEMINIMolGenerator",
    "GenerationConfig",
]
