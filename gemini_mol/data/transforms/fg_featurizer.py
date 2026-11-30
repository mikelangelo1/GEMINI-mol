"""
Functional group featurizers for molecular data.

Transforms that detect and encode functional groups in ligands,
providing richer chemical representations than atom-level features alone.
"""

import torch
import numpy as np
from typing import Dict, Any
import logging

from ._base import BaseTransform, register_transform
from ..functional_groups import (
    FunctionalGroupDetector,
    get_num_fg_types,
    FG_NAME_TO_INDEX,
    NUM_FG_TYPES,
)

logger = logging.getLogger(__name__)


@register_transform('featurize_ligand_fg')
class FeaturizeLigandFunctionalGroup(BaseTransform):
    """
    Encode ligand atoms by functional group membership.

    Detects 25+ functional groups (benzene, amide, carboxyl, etc.) and assigns
    each atom to the most specific group it belongs to.

    Args:
        use_as_primary: If True, use FG types as primary atom_type feature.
                       If False, add as separate fg_type feature alongside atom_type.

    Features created:
        - ligand['fg_types']: Functional group indices [num_atoms]
        - ligand['atom_type']: FG indices if use_as_primary=True

    Example:
        >>> transform = FeaturizeLigandFunctionalGroup()
        >>> data = transform(data)
        >>> data['ligand']['fg_types']  # FG indices [N]
        array([0, 0, 0, 0, 0, 0, 6, 6, 6, ...])
        #      benzene atoms    amide atoms
    """

    def __init__(self, use_as_primary: bool = True):
        super().__init__()
        self.use_as_primary = use_as_primary
        self.detector = None  # Lazy initialization
        self.num_fg_types = NUM_FG_TYPES

        logger.info(
            f"FeaturizeLigandFunctionalGroup: num_types={self.num_fg_types}, "
            f"use_as_primary={use_as_primary}"
        )

    def _ensure_detector(self):
        """Lazy initialization of detector (requires RDKit)."""
        if self.detector is None:
            self.detector = FunctionalGroupDetector()

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect functional groups and encode ligand atoms.

        Args:
            data: Data dictionary with 'ligand' key

        Returns:
            Data with ligand['fg_type'] and optionally ligand['atom_type']
        """
        if 'ligand' not in data or not data['ligand']:
            logger.warning("No ligand data found, skipping FG featurization")
            return data

        ligand = data['ligand']

        # Need to reconstruct RDKit molecule from ligand data
        rdmol = self._reconstruct_mol_from_ligand(ligand)

        if rdmol is None:
            logger.warning("Could not reconstruct molecule, using fallback")
            # Fallback: assign all atoms to "Others"
            num_atoms = len(ligand.get('element', ligand.get('pos', [])))
            fg_types = np.full(num_atoms, FG_NAME_TO_INDEX['Others'], dtype=np.int64)
        else:
            # Detect functional groups
            self._ensure_detector()
            fg_types = self.detector.detect_groups(rdmol)

        # Store functional group types (plural to match encoders)
        ligand['fg_types'] = fg_types

        # Optionally use FG as primary atom type feature
        if self.use_as_primary:
            ligand['atom_type'] = fg_types
            logger.debug(f"Using FG types as primary features for {len(fg_types)} atoms")
        else:
            logger.debug(f"Added FG types as additional features for {len(fg_types)} atoms")

        # Keep element for backward compatibility
        if 'element' in ligand:
            ligand['element'] = ligand['element']

        # Add flag indicating this is ligand
        ligand['lig_flag'] = np.ones(len(fg_types), dtype=np.bool_)

        return data

    def _reconstruct_mol_from_ligand(self, ligand: Dict[str, Any]):
        """
        Reconstruct RDKit molecule from ligand dictionary.

        Tries multiple methods in order:
        1. From SMILES if available
        2. From 3D coordinates + bonds
        3. Returns None if reconstruction fails

        Args:
            ligand: Ligand dictionary

        Returns:
            RDKit Mol object or None
        """
        try:
            from rdkit import Chem
        except ImportError:
            logger.warning("RDKit not available")
            return None

        # Method 1: From SMILES (best if available)
        if 'smiles' in ligand and ligand['smiles']:
            try:
                mol = Chem.MolFromSmiles(ligand['smiles'])
                if mol is not None:
                    return mol
            except Exception as e:
                logger.debug(f"Could not parse SMILES: {e}")

        # Method 2: Build from atoms and bonds
        try:
            elements = ligand.get('element')
            if elements is None:
                return None

            if isinstance(elements, torch.Tensor):
                elements = elements.cpu().numpy()
            elif not isinstance(elements, np.ndarray):
                elements = np.array(elements)

            # Create editable molecule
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

                # bond_index is typically [2, M] with bidirectional edges
                # We only need to add each bond once
                added_bonds = set()

                if len(bond_index.shape) == 2 and bond_index.shape[0] == 2:
                    for i in range(bond_index.shape[1]):
                        src = int(bond_index[0, i])
                        dst = int(bond_index[1, i])

                        # Skip if already added (bidirectional edges)
                        bond_id = tuple(sorted([src, dst]))
                        if bond_id in added_bonds:
                            continue

                        # Map bond type integer to RDKit bond type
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
                            # An AROMATIC bond needs its atoms flagged aromatic or SanitizeMol's
                            # kekulization fails (only matters on the no-SMILES fallback path).
                            if btype == 4:
                                mol.GetAtomWithIdx(src).SetIsAromatic(True)
                                mol.GetAtomWithIdx(dst).SetIsAromatic(True)
                        except Exception as e:
                            logger.debug(f"Could not add bond {src}-{dst}: {e}")

            # Convert to regular Mol and sanitize
            mol = mol.GetMol()

            # Try to sanitize (aromaticity perception, etc.)
            try:
                Chem.SanitizeMol(mol)
            except:
                # Partial sanitization if full fails
                try:
                    Chem.SanitizeMol(
                        mol,
                        sanitizeOps=Chem.SANITIZE_ALL^Chem.SANITIZE_PROPERTIES
                    )
                except:
                    logger.debug("Sanitization failed, using unsanitized mol")

            return mol

        except Exception as e:
            logger.debug(f"Could not reconstruct molecule from atoms/bonds: {e}")
            return None

    def __repr__(self) -> str:
        return (
            f"FeaturizeLigandFunctionalGroup(num_types={self.num_fg_types}, "
            f"use_as_primary={self.use_as_primary})"
        )


@register_transform('featurize_ligand_hybrid')
class FeaturizeLigandHybrid(BaseTransform):
    """
    Hybrid featurization: Functional groups + atom-level features.

    Combines functional group information with detailed atom-level features
    (hybridization, aromaticity) for maximum chemical information.

    Creates two parallel feature streams:
        - ligand['fg_type']: Functional group indices
        - ligand['atom_type']: Atom-level categorical indices

    Args:
        atom_mode: Atom-level encoding mode ('basic', 'add_aromatic', 'full')

    Example:
        >>> transform = FeaturizeLigandHybrid(atom_mode='add_aromatic')
        >>> data = transform(data)
        >>> data['ligand']['fg_type']     # Functional group stream
        >>> data['ligand']['atom_type']   # Atom-level stream
    """

    def __init__(self, atom_mode: str = 'add_aromatic'):
        super().__init__()
        self.atom_mode = atom_mode

        # Import here to avoid circular imports
        from .categorical_featurizer import FeaturizeLigandCategorical

        self.fg_featurizer = FeaturizeLigandFunctionalGroup(use_as_primary=False)
        self.atom_featurizer = FeaturizeLigandCategorical(mode=atom_mode)

        logger.info(f"FeaturizeLigandHybrid: atom_mode={atom_mode}")

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply both FG and atom-level featurization."""
        # Apply functional group featurization
        data = self.fg_featurizer(data)

        # Apply atom-level featurization
        data = self.atom_featurizer(data)

        logger.debug("Applied hybrid featurization (FG + atom-level)")

        return data

    def __repr__(self) -> str:
        return f"FeaturizeLigandHybrid(atom_mode='{self.atom_mode}')"
