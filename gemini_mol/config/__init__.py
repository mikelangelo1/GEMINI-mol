"""
Configuration Management for GEMINI-Mol.

This module provides centralized, validated configuration management using
immutable dataclasses. All configuration should go through these classes
to ensure consistency and type safety.

Key Design Principles:
- Immutability: Configs are frozen after creation
- Validation: All values validated at initialization
- Type Safety: Full type hints with runtime checking
- Serialization: Easy YAML/JSON import/export
"""

# Import ModelConfig from the canonical definition in models/
from ..models.config import ModelConfig
from .generation_config import GenerationConfig
from .training_config import TrainingConfig
from .diffusion_config import DiffusionConfig

__all__ = [
    'ModelConfig',
    'GenerationConfig',
    'TrainingConfig',
    'DiffusionConfig',
]
