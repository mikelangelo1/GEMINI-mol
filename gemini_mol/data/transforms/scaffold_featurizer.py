"""
Scaffold featurizers for molecular data.

Transforms that extract and encode scaffold information,
providing Level 4 features for structure-activity relationships.
"""

import torch
import numpy as np
from typing import Dict, Any, Optional
import logging

from ._base import BaseTransform, register_transform
from ..scaffold_utils import (
    ScaffoldDecomposer,
    HierarchicalScaffoldAnalyzer,
    create_scaffold_fingerprint,
)

logger = logging.getLogger(__name__)


@register_transform('add_scaffold_features')
class AddScaffoldFeatures(BaseTransform):
    """
    Add Murcko scaffold features to molecular data.

    Extracts scaffold information including:
    - Scaffold SMILES
    - Scaffold atom mask (which atoms belong to scaffold)
    - Number of attachment points
    - R-group information
    - Scaffold fingerprint (optional)

    Args:
        use_fingerprint: If True, compute Morgan fingerprint of scaffold
        fingerprint_radius: Radius for Morgan fingerprint
        fingerprint_bits: Number of bits in fingerprint
        include_hierarchy: If True, include hierarchical scaffold analysis

    Features created:
        - ligand['scaffold_smiles']: Scaffold SMILES string
        - ligand['is_scaffold']: [num_atoms] boolean mask
        - ligand['num_scaffold_atoms']: Number of atoms in scaffold
        - ligand['num_attachments']: Number of attachment points
        - ligand['scaffold_fingerprint']: [n_bits] binary array (optional)
        - ligand['has_scaffold']: Boolean flag

    Example:
        >>> transform = AddScaffoldFeatures()
        >>> data = transform(data)
        >>> data['ligand']['scaffold_smiles']
        'c1ccc(cc1)C'
        >>> data['ligand']['is_scaffold']
        array([True, True, True, True, True, True, True, False, False])
    """

    def __init__(
        self,
        use_fingerprint: bool = False,
        fingerprint_radius: int = 2,
        fingerprint_bits: int = 1024,
        include_hierarchy: bool = False
    ):
        super().__init__()
        self.use_fingerprint = use_fingerprint
        self.fingerprint_radius = fingerprint_radius
        self.fingerprint_bits = fingerprint_bits
        self.include_hierarchy = include_hierarchy

        # Lazy initialization
        self.decomposer = None
        self.hierarchy_analyzer = None

        logger.info(
            f"AddScaffoldFeatures: fingerprint={use_fingerprint}, "
            f"hierarchy={include_hierarchy}"
        )

    def _ensure_initialized(self):
        """Lazy initialization of decomposer."""
        if self.decomposer is None:
            self.decomposer = ScaffoldDecomposer()
        if self.include_hierarchy and self.hierarchy_analyzer is None:
            self.hierarchy_analyzer = HierarchicalScaffoldAnalyzer()

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract scaffold features and add to data.

        Args:
            data: Data dictionary with 'ligand' key

        Returns:
            Data with added scaffold features
        """
        if 'ligand' not in data or not data['ligand']:
            logger.warning("No ligand data found, skipping scaffold extraction")
            data.setdefault('ligand', {})['has_scaffold'] = False
            return data

        ligand = data['ligand']

        # Reconstruct RDKit molecule
        mol = self._reconstruct_mol_from_ligand(ligand)

        if mol is None:
            logger.warning("Could not reconstruct molecule, skipping scaffold")
            ligand['has_scaffold'] = False
            return data

        # Initialize
        self._ensure_initialized()

        # Get scaffold information
        try:
            scaffold_info = self.decomposer.get_scaffold_info(mol)

            if not scaffold_info.get('has_scaffold', False):
                ligand['has_scaffold'] = False
                return data

            # Store scaffold features
            ligand['scaffold_smiles'] = scaffold_info['smiles']
            ligand['num_scaffold_atoms'] = scaffold_info['num_atoms']
            ligand['num_rings'] = scaffold_info['num_rings']
            ligand['num_aromatic_rings'] = scaffold_info['num_aromatic_rings']
            ligand['num_attachments'] = scaffold_info['num_attachments']
            ligand['attachment_atoms'] = scaffold_info['attachment_atoms']
            ligand['r_group_count'] = scaffold_info['r_group_count']
            ligand['has_scaffold'] = True

            # Create scaffold atom mask
            scaffold_mask = self.decomposer.create_scaffold_mask(mol)
            if scaffold_mask is not None:
                ligand['is_scaffold'] = scaffold_mask
            else:
                ligand['is_scaffold'] = np.zeros(mol.GetNumAtoms(), dtype=bool)

            # Compute fingerprint if requested
            if self.use_fingerprint:
                fp = create_scaffold_fingerprint(
                    mol,
                    radius=self.fingerprint_radius,
                    n_bits=self.fingerprint_bits
                )
                if fp is not None:
                    ligand['scaffold_fingerprint'] = fp

            # Hierarchical analysis if requested
            if self.include_hierarchy:
                hierarchy = self.hierarchy_analyzer.get_scaffold_hierarchy(mol)
                ligand['scaffold_hierarchy'] = hierarchy

            logger.debug(
                f"Extracted scaffold: {scaffold_info['smiles']} "
                f"({scaffold_info['num_atoms']} atoms, "
                f"{scaffold_info['num_attachments']} attachments)"
            )

        except Exception as e:
            logger.warning(f"Scaffold extraction failed: {e}")
            ligand['has_scaffold'] = False

        return data

    def _reconstruct_mol_from_ligand(self, ligand: Dict[str, Any]):
        """
        Reconstruct RDKit molecule from ligand dictionary.

        Same as in fg_frame_featurizer.py - consider refactoring to shared utility.
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
        except ImportError:
            logger.warning("RDKit not available")
            return None

        # Method 1: Use stored mol if available
        if 'rdmol' in ligand and ligand['rdmol'] is not None:
            return ligand['rdmol']

        # Method 2: From SMILES
        if 'smiles' in ligand and ligand['smiles']:
            try:
                mol = Chem.MolFromSmiles(ligand['smiles'])
                if mol is not None:
                    return mol
            except Exception as e:
                logger.debug(f"Could not parse SMILES: {e}")

        # Method 3: Build from atoms and bonds
        try:
            elements = ligand.get('element')
            if elements is None:
                return None

            if isinstance(elements, torch.Tensor):
                elements = elements.cpu().numpy()
            elif not isinstance(elements, np.ndarray):
                elements = np.array(elements)

            # Create molecule
            mol = Chem.RWMol()

            # Add atoms
            for atomic_num in elements:
                atom = Chem.Atom(int(atomic_num))
                mol.AddAtom(atom)

            # Add bonds if available
            if 'bond_index' in ligand and 'bond_type' in ligand:
                bond_index = ligand['bond_index']
                bond_type = ligand['bond_type']

                if isinstance(bond_index, torch.Tensor):
                    bond_index = bond_index.cpu().numpy()
                if isinstance(bond_type, torch.Tensor):
                    bond_type = bond_type.cpu().numpy()

                # Add bonds (handle bidirectional)
                added_bonds = set()
                if len(bond_index.shape) == 2 and bond_index.shape[0] == 2:
                    for i in range(bond_index.shape[1]):
                        src = int(bond_index[0, i])
                        dst = int(bond_index[1, i])

                        bond_id = tuple(sorted([src, dst]))
                        if bond_id in added_bonds:
                            continue

                        btype = int(bond_type[i])
                        if btype == 1:
                            rdkit_bond = Chem.BondType.SINGLE
                        elif btype == 2:
                            rdkit_bond = Chem.BondType.DOUBLE
                        elif btype == 3:
                            rdkit_bond = Chem.BondType.TRIPLE
                        elif btype == 4:
                            rdkit_bond = Chem.BondType.AROMATIC
                        else:
                            rdkit_bond = Chem.BondType.SINGLE

                        try:
                            mol.AddBond(src, dst, rdkit_bond)
                            added_bonds.add(bond_id)
                        except:
                            pass

            mol = mol.GetMol()

            # Try to sanitize
            try:
                Chem.SanitizeMol(mol)
            except:
                try:
                    Chem.SanitizeMol(
                        mol,
                        sanitizeOps=Chem.SANITIZE_ALL^Chem.SANITIZE_PROPERTIES
                    )
                except:
                    logger.debug("Sanitization failed")

            return mol

        except Exception as e:
            logger.debug(f"Could not reconstruct molecule: {e}")
            return None

    def __repr__(self) -> str:
        return (
            f"AddScaffoldFeatures("
            f"fingerprint={self.use_fingerprint}, "
            f"hierarchy={self.include_hierarchy}"
            f")"
        )


@register_transform('scaffold_constrained_mask')
class ScaffoldConstrainedMask(BaseTransform):
    """
    Create masks for scaffold-constrained generation.

    Marks which atoms/positions should be fixed (scaffold)
    vs. which can be generated (R-groups).

    This enables scaffold-constrained molecular generation:
    - Fix the scaffold structure
    - Generate diverse R-groups

    Args:
        constrain_scaffold: If True, mark scaffold atoms as fixed
        constrain_positions: If True, also fix 3D positions of scaffold atoms

    Features created:
        - ligand['generation_mask']: [num_atoms] boolean (True = can generate)
        - ligand['fixed_atoms']: [num_atoms] boolean (True = fixed)
        - ligand['fixed_positions']: [num_atoms] boolean (optional)

    Example:
        >>> transform = ScaffoldConstrainedMask(constrain_scaffold=True)
        >>> data = transform(data)
        >>> data['ligand']['fixed_atoms']
        array([True, True, True, True, True, True, True, False, False])
        #      scaffold atoms (fixed)              R-groups (can generate)
    """

    def __init__(
        self,
        constrain_scaffold: bool = True,
        constrain_positions: bool = False
    ):
        super().__init__()
        self.constrain_scaffold = constrain_scaffold
        self.constrain_positions = constrain_positions

        logger.info(
            f"ScaffoldConstrainedMask: scaffold={constrain_scaffold}, "
            f"positions={constrain_positions}"
        )

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create scaffold constraint masks.

        Args:
            data: Data dictionary with 'ligand' key

        Returns:
            Data with added constraint masks
        """
        if 'ligand' not in data or not data['ligand']:
            return data

        ligand = data['ligand']

        # Need scaffold information
        if not ligand.get('has_scaffold', False):
            logger.warning("No scaffold information, cannot create constraint mask")
            return data

        # Get scaffold mask
        is_scaffold = ligand.get('is_scaffold')
        if is_scaffold is None:
            logger.warning("No scaffold mask found")
            return data

        num_atoms = len(is_scaffold)

        # Create constraint masks
        if self.constrain_scaffold:
            # Scaffold atoms are fixed, R-group atoms can be generated
            fixed_atoms = is_scaffold
            generation_mask = ~is_scaffold
        else:
            # All atoms can be generated
            fixed_atoms = np.zeros(num_atoms, dtype=bool)
            generation_mask = np.ones(num_atoms, dtype=bool)

        ligand['fixed_atoms'] = fixed_atoms
        ligand['generation_mask'] = generation_mask

        # Position constraints (optional)
        if self.constrain_positions:
            ligand['fixed_positions'] = fixed_atoms.copy()

        logger.debug(
            f"Created constraint mask: {fixed_atoms.sum()} fixed, "
            f"{generation_mask.sum()} can generate"
        )

        return data

    def __repr__(self) -> str:
        return (
            f"ScaffoldConstrainedMask("
            f"scaffold={self.constrain_scaffold}, "
            f"positions={self.constrain_positions}"
            f")"
        )


@register_transform('add_complete_structure_features')
class AddCompleteStructureFeatures(BaseTransform):
    """
    Combined transform: FG + Frames + Scaffolds.

    Applies all structural feature transforms in sequence:
    1. Functional group detection
    2. Local coordinate frames
    3. Scaffold decomposition

    This provides the complete feature hierarchy (Levels 1-4)!

    Args:
        use_fg_frames: Include FG local coordinate frames
        use_scaffolds: Include scaffold decomposition
        use_scaffold_fingerprint: Compute scaffold fingerprints

    Example:
        >>> transform = AddCompleteStructureFeatures()
        >>> data = transform(data)
        >>> # Has FG types, frames, AND scaffold info!
    """

    def __init__(
        self,
        use_fg_frames: bool = True,
        use_scaffolds: bool = True,
        use_scaffold_fingerprint: bool = False
    ):
        super().__init__()
        self.use_fg_frames = use_fg_frames
        self.use_scaffolds = use_scaffolds
        self.use_scaffold_fingerprint = use_scaffold_fingerprint

        # Import here to avoid circular imports
        from .fg_frame_featurizer import AddFGGeometricFeatures

        # Create sub-transforms
        if use_fg_frames:
            self.fg_transform = AddFGGeometricFeatures(
                fg_mode='fg_only',
                use_frames=True
            )
        else:
            self.fg_transform = None

        if use_scaffolds:
            self.scaffold_transform = AddScaffoldFeatures(
                use_fingerprint=use_scaffold_fingerprint
            )
        else:
            self.scaffold_transform = None

        logger.info(
            f"AddCompleteStructureFeatures: "
            f"FG_frames={use_fg_frames}, scaffolds={use_scaffolds}"
        )

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply all structural feature transforms."""
        # Apply FG + frames
        if self.fg_transform is not None:
            data = self.fg_transform(data)

        # Apply scaffold decomposition
        if self.scaffold_transform is not None:
            data = self.scaffold_transform(data)

        return data

    def __repr__(self) -> str:
        return (
            f"AddCompleteStructureFeatures("
            f"fg_frames={self.use_fg_frames}, "
            f"scaffolds={self.use_scaffolds}"
            f")"
        )
