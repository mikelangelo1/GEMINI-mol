"""
Transform system for GEMINI-Mol datasets.

Provides a registry-based transform pipeline for data preprocessing
and conversion to PyTorch Geometric format.
"""

from ._base import (
    BaseTransform,
    register_transform,
    get_transform,
    Compose
)
from .featurizer import AtomFeaturizer, EdgeFeaturizer
from .pyg_converter import PyGConverter, NormalizePositions
from .categorical_featurizer import (
    FeaturizeLigandCategorical,
    FeaturizeProteinCategorical,
    MergeProteinLigandCategorical,
)
from .fg_featurizer import (
    FeaturizeLigandFunctionalGroup,
    FeaturizeLigandHybrid,
)
from .fg_frame_featurizer import (
    AddFGFrames,
    AddFGGeometricFeatures,
)
from .scaffold_featurizer import (
    AddScaffoldFeatures,
    ScaffoldConstrainedMask,
    AddCompleteStructureFeatures,
)
from .protein_sidechain_featurizer import (
    FeaturizeProteinSidechain,
    FeaturizeProteinTorsion,
    FeaturizeProteinComplete,
)

__all__ = [
    'BaseTransform',
    'register_transform',
    'get_transform',
    'Compose',
    'AtomFeaturizer',
    'EdgeFeaturizer',
    'PyGConverter',
    'NormalizePositions',
    'FeaturizeLigandCategorical',
    'FeaturizeProteinCategorical',
    'MergeProteinLigandCategorical',
    'FeaturizeLigandFunctionalGroup',
    'FeaturizeLigandHybrid',
    'AddFGFrames',
    'AddFGGeometricFeatures',
    'AddScaffoldFeatures',
    'ScaffoldConstrainedMask',
    'AddCompleteStructureFeatures',
    'FeaturizeProteinSidechain',
    'FeaturizeProteinTorsion',
    'FeaturizeProteinComplete',
]
