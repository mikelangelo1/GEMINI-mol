"""
Surrogate Models for Multi-Objective Optimization.

Modularized surrogate model implementations for differentiable approximation
of non-differentiable molecular properties.
"""

from .chemprop_surrogate import ChempropSurrogate
from .admet_surrogate import ADMETAISurrogate
from .vina_surrogate import AutoDockVinaSurrogate

try:
    from .gnina_surrogate import GninaSurrogate
except ImportError:
    GninaSurrogate = None

from .ensemble import SurrogateModelEnsemble

__all__ = [
    'ChempropSurrogate',
    'ADMETAISurrogate',
    'AutoDockVinaSurrogate',
    'GninaSurrogate',
    'SurrogateModelEnsemble',
]
