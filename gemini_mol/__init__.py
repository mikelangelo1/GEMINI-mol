"""GEMINI-Mol: structure-based de novo molecular generation.

Generates complete 3D molecules conditioned on a protein binding pocket, using
an SE(3)-equivariant denoising diffusion model with uncertainty-guided
rejection sampling and multi-objective scoring.
"""

__version__ = "2.0.0"
__author__ = "Oluwasola Michael"

# Do not import molgrid or gninatorch at module level: molgrid's Boost.Python
# bindings overwrite RDKit's vector<int> type converters, which breaks
# QED.qed(), RingInfo.AtomRings() and the SA score. They are imported lazily in
# models/surrogates/gnina_surrogate.py, only when gnina scoring is requested.

from . import cli, core, evaluators, integration, models, utils, visualization
from .core.diffusion import (
    DiffusionDenoiser,
    DiffusionLoss,
    DiffusionScheduler,
    NoisePredictor,
    SinusoidalTimestepEmbedding,
)
from .core.generation import GEMINIMolGenerator, GenerationConfig
from .engine.trainer import Trainer
from .evaluators.evaluate import GEMINIMolEvaluator
from .integration import (
    VisualizationIntegration,
    integrate_visualizations_with_evaluation,
)
from .models.se3_gnn_model import GeminiMol, ModelConfig
from .visualization import (
    MasterVisualizer,
    create_comprehensive_visualization_suite,
    create_publication_ready_suite,
)

__all__ = [
    '__version__',
    '__author__',
    'models',
    'core',
    'utils',
    'evaluators',
    'cli',
    'visualization',
    'integration',
    'GeminiMol',
    'ModelConfig',
    'GEMINIMolGenerator',
    'GenerationConfig',
    'Trainer',
    'GEMINIMolEvaluator',
    'DiffusionScheduler',
    'DiffusionLoss',
    'DiffusionDenoiser',
    'SinusoidalTimestepEmbedding',
    'NoisePredictor',
    'MasterVisualizer',
    'create_comprehensive_visualization_suite',
    'create_publication_ready_suite',
    'VisualizationIntegration',
    'integrate_visualizations_with_evaluation',
]
