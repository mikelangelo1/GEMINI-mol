"""
Data module for GEMINI-Mol.

This module provides a clean, modular architecture for dataset management:
- storage: LMDB database operations
- parsers: Protein and ligand file parsing
- validators: Data quality validation
- transforms: Data transformation pipeline
- dataset: Clean ProteinLigandDataset class
- constants: Molecular and protein feature encoding constants
"""

from .types import ProteinLigandData
from .dataset import ProteinLigandDataset
from .storage import LMDBStorage
from .parsers import PDBProteinParser, parse_sdf_file
from .validators import ProteinValidator, LigandValidator, ValidationResult
from .transforms import (
    BaseTransform,
    register_transform,
    get_transform,
    Compose,
    AtomFeaturizer,
    EdgeFeaturizer,
    PyGConverter,
    NormalizePositions,
    FeaturizeLigandCategorical,
    FeaturizeProteinCategorical,
    MergeProteinLigandCategorical,
)
from .constants import (
    get_num_atom_types,
    get_num_bond_types,
    get_num_aa_types,
    NUM_ATOM_TYPES,
)
from .functional_groups import (
    FunctionalGroupDetector,
    get_num_fg_types,
    NUM_FG_TYPES,
)
from .fg_frames import FGFrameComputer
from .fg_canonical_geometries import (
    get_canonical_geometry,
    get_frame_atoms,
    CANONICAL_FG_GEOMETRIES,
)
from .scaffold_utils import (
    ScaffoldDecomposer,
    HierarchicalScaffoldAnalyzer,
    get_scaffold_smiles,
)
from .protein_constants import (
    AA,
    BBHeavyAtom,
    MAX_NUM_HEAVY_ATOMS,
    get_aa_from_name,
    get_num_chi_angles,
)
from .torsion_angles import (
    get_chi_angles,
    get_backbone_torsions,
    extract_torsion_angles_from_pdb,
)

__all__ = [
    # Data types
    'ProteinLigandData',

    # Dataset
    'ProteinLigandDataset',

    # Storage
    'LMDBStorage',

    # Parsers
    'PDBProteinParser',
    'parse_sdf_file',

    # Validators
    'ProteinValidator',
    'LigandValidator',
    'ValidationResult',

    # Transforms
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

    # Constants
    'get_num_atom_types',
    'get_num_bond_types',
    'get_num_aa_types',
    'NUM_ATOM_TYPES',

    # Functional Groups
    'FunctionalGroupDetector',
    'get_num_fg_types',
    'NUM_FG_TYPES',

    # FG Frames
    'FGFrameComputer',
    'get_canonical_geometry',
    'get_frame_atoms',
    'CANONICAL_FG_GEOMETRIES',

    # Scaffolds
    'ScaffoldDecomposer',
    'HierarchicalScaffoldAnalyzer',
    'get_scaffold_smiles',

    # Protein Constants
    'AA',
    'BBHeavyAtom',
    'MAX_NUM_HEAVY_ATOMS',
    'get_aa_from_name',
    'get_num_chi_angles',

    # Torsion Angles
    'get_chi_angles',
    'get_backbone_torsions',
    'extract_torsion_angles_from_pdb',
]
