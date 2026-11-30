"""
GEMINI-Mol Generation Module.

Implements the complete molecular generation pipeline:
    - SE(3)-equivariant diffusion with classifier-free guidance
    - Uncertainty-guided rejection sampling (Algorithm 1-2)
    - Multi-objective Pareto optimization with learned + gradient guidance (Section 3.3)
    - Multi-target selectivity control (Section 3.4, Algorithm 3)
    - 3D coordinate → molecule reconstruction and validation

Public API:
    GEMINIMolGenerator  — Main orchestrator
    GenerationConfig    — Configuration dataclass
    GenerationResult    — Typed result container with molecules + metrics
"""

from .base_generator import GEMINIMolGenerator, GenerationResult
from ...config.generation_config import GenerationConfig

__all__ = [
    "GEMINIMolGenerator",
    "GenerationConfig",
    "GenerationResult",
]