"""
Models for GEMINI-Mol.

This module contains the neural network models used for molecular generation,
including SE3-equivariant transformers, unified graph neural networks, and
combined architectures with structural feature encoders.
"""

from .se3_gnn_model import GeminiMol, ModelConfig, create_combined_model
from .pre_generation import PreGenerationModel

# Feature encoders
from .categorical_embeddings import (
    CategoricalEmbedding,
    ProteinLigandEmbedding,
    create_embedding_layer
)
from .protein_encoder import (
    ProteinSidechainEncoder,
    TorsionAngleEncoder,
    CombinedProteinEncoder
)
from .ligand_encoder import (
    FunctionalGroupEncoder,
    FGFrameEncoder,
    ScaffoldEncoder,
    CombinedLigandEncoder
)

__all__ = [
    # Core models
    "GeminiMol",
    "ModelConfig",
    "create_combined_model",
    "PreGenerationModel",

    # Categorical embeddings (Level 0)
    "CategoricalEmbedding",
    "ProteinLigandEmbedding",
    "create_embedding_layer",

    # Protein encoders (Levels 5-6)
    "ProteinSidechainEncoder",
    "TorsionAngleEncoder",
    "CombinedProteinEncoder",

    # Ligand encoders (Levels 2-4)
    "FunctionalGroupEncoder",
    "FGFrameEncoder",
    "ScaffoldEncoder",
    "CombinedLigandEncoder",
]
