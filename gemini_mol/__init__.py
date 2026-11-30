"""GEMINI-Mol: structure-based de novo molecular generation.

Generates complete 3D molecules conditioned on a protein binding pocket, using
an SE(3)-equivariant denoising diffusion model with uncertainty-guided
rejection sampling and multi-objective scoring.
"""

__version__ = "2.0.0"
__author__ = "Michael Akinola Oluwasola"

# Do not import molgrid or gninatorch at module level: molgrid's Boost.Python
# bindings overwrite RDKit's vector<int> type converters, which breaks
# QED.qed(), RingInfo.AtomRings() and the SA score. They are imported lazily in
# models/surrogates/gnina_surrogate.py, only when gnina scoring is requested.

from . import cli, core, evaluators, models, utils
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
from .models.se3_gnn_model import GeminiMol, ModelConfig

__all__ = [
    '__version__',
    '__author__',
    'models',
    'core',
    'utils',
    'evaluators',
    'cli',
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
]
