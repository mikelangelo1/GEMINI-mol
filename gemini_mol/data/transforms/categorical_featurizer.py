"""
Categorical featurizers for atoms and residues.

Converts chemical properties (element, hybridization, aromaticity) into
categorical atom type indices for embedding layers.

"""

import torch
import numpy as np
from typing import Dict, Any, List
import logging

from ._base import BaseTransform, register_transform
from ..constants import (
    get_atom_type_index,
    get_num_atom_types,
    NUM_AA_TYPES,
    AA_NAME_TO_INDEX,
    AA_SYMBOL_TO_INDEX,
    NON_STANDARD_AA_SUBSTITUTIONS,
    HYBRIDIZATION_MAP,
)

logger = logging.getLogger(__name__)


@register_transform('featurize_ligand_categorical')
class FeaturizeLigandCategorical(BaseTransform):
    """
    Convert ligand atoms to categorical indices.

    Encodes atoms as (element, hybridization, aromaticity) → categorical index.

    Args:
        mode: Encoding mode
            - 'basic': Only element (8 types)
            - 'add_aromatic': Element + aromaticity (13 types)
            - 'full': Element + hybridization + aromaticity (23 types)

    Example:
        >>> transform = FeaturizeLigandCategorical(mode='add_aromatic')
        >>> data = transform(data)
        >>> data['ligand']['atom_type']  # Categorical indices [N]
    """

    def __init__(self, mode: str = 'add_aromatic'):
        super().__init__()
        self.mode = mode
        self.num_atom_types = get_num_atom_types(mode)
        logger.info(f"FeaturizeLigandCategorical: mode={mode}, num_types={self.num_atom_types}")

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert ligand atoms to categorical indices.

        Args:
            data: Data dictionary with 'ligand' key

        Returns:
            Data with ligand['atom_type'] added as categorical indices
        """
        if 'ligand' not in data or not data['ligand']:
            logger.warning("No ligand data found, skipping featurization")
            return data

        ligand = data['ligand']

        # Extract atomic properties
        elements = ligand.get('element')
        hybridizations = ligand.get('hybridization', [])
        is_aromatic = ligand.get('is_aromatic', [])

        if elements is None or len(elements) == 0:
            logger.warning("No elements found in ligand")
            return data

        # Convert to numpy arrays if needed
        if isinstance(elements, torch.Tensor):
            elements = elements.cpu().numpy()
        elif not isinstance(elements, np.ndarray):
            elements = np.array(elements)

        num_atoms = len(elements)

        # Default values if not present
        if not hybridizations or len(hybridizations) == 0:
            hybridizations = ['SP3'] * num_atoms
            logger.debug("No hybridization info, defaulting to SP3")

        if not hasattr(is_aromatic, '__len__') or len(is_aromatic) == 0:
            # Per-atom aromaticity is not stored explicitly in the processed data, but
            # the aromatic BONDS are (bond_type == AROMATIC). Derive per-atom aromaticity
            # from them: an atom incident to any aromatic bond is aromatic. Previously
            # this silently defaulted to all-False, so the 'add_aromatic' encoding NEVER
            # produced aromatic atom types — the model had no aromatic labels to learn
            # from and could never generate aromatic rings (root cause of aromatic=0).
            AROMATIC_BOND = 4
            is_aromatic = [False] * num_atoms
            bond_index = ligand.get('bond_index')
            bond_type = ligand.get('bond_type')
            if bond_index is not None and bond_type is not None and len(bond_type) > 0:
                bi = (bond_index.cpu().numpy() if isinstance(bond_index, torch.Tensor)
                      else np.asarray(bond_index))
                bt = (bond_type.cpu().numpy() if isinstance(bond_type, torch.Tensor)
                      else np.asarray(bond_type))
                for e in range(bt.shape[0]):
                    if int(bt[e]) == AROMATIC_BOND:
                        a, b = int(bi[0, e]), int(bi[1, e])
                        if 0 <= a < num_atoms:
                            is_aromatic[a] = True
                        if 0 <= b < num_atoms:
                            is_aromatic[b] = True
            else:
                logger.debug("No aromaticity info and no bonds; defaulting to False")

        # Convert hybridization strings to standard format
        hybridizations_cleaned = []
        for hyb in hybridizations:
            # Handle RDKit hybridization format
            if hyb.startswith('SP3D2'):
                hybridizations_cleaned.append('SP3D2')
            elif hyb.startswith('SP3D'):
                hybridizations_cleaned.append('SP3D')
            elif hyb.startswith('SP3'):
                hybridizations_cleaned.append('SP3')
            elif hyb.startswith('SP2'):
                hybridizations_cleaned.append('SP2')
            elif hyb.startswith('SP'):
                hybridizations_cleaned.append('SP')
            elif hyb.startswith('S'):
                hybridizations_cleaned.append('S')
            else:
                hybridizations_cleaned.append('SP3')  # Default
                logger.debug(f"Unknown hybridization '{hyb}', using SP3")

        # Convert to categorical indices
        atom_types = []
        for i in range(num_atoms):
            elem = int(elements[i])
            hyb = hybridizations_cleaned[i]
            arom = bool(is_aromatic[i])

            try:
                atom_type_idx = get_atom_type_index(elem, hyb, arom, mode=self.mode)
                atom_types.append(atom_type_idx)
            except (KeyError, ValueError) as e:
                logger.debug(f"Unknown atom type ({elem}, {hyb}, {arom}), using default")
                # Default to carbon SP3
                atom_type_idx = get_atom_type_index(6, 'SP3', False, mode=self.mode)
                atom_types.append(atom_type_idx)

        # Store as numpy array
        ligand['atom_type'] = np.array(atom_types, dtype=np.int64)

        # Keep element for backward compatibility
        ligand['element'] = elements

        # Add flag indicating this is ligand
        ligand['lig_flag'] = np.ones(num_atoms, dtype=np.bool_)

        logger.debug(f"Featurized {num_atoms} ligand atoms in mode '{self.mode}'")

        return data

    def __repr__(self) -> str:
        return f"FeaturizeLigandCategorical(mode='{self.mode}', num_types={self.num_atom_types})"


@register_transform('featurize_protein_categorical')
class FeaturizeProteinCategorical(BaseTransform):
    """
    Convert protein residues to categorical indices.

    Encodes amino acid types as categorical indices (0-20).

    Args:
        use_residue_level: If True, use residue-level encoding. If False, use atom-level.
        use_sidechain: If True, use sidechain heavy atom representation (requires
                      protein data with pos_heavyatom). Falls back to atom-level if not available.

    Example:
        >>> transform = FeaturizeProteinCategorical()
        >>> data = transform(data)
        >>> data['protein']['aa_type']  # Categorical indices

        >>> # With sidechain features
        >>> transform = FeaturizeProteinCategorical(use_sidechain=True)
        >>> data = transform(data)
        >>> data['protein']['pos_heavyatom']  # (num_res, 15, 3)
    """

    def __init__(
        self,
        use_residue_level: bool = False,
        use_sidechain: bool = False
    ):
        super().__init__()
        self.use_residue_level = use_residue_level
        self.use_sidechain = use_sidechain
        self.num_aa_types = NUM_AA_TYPES
        logger.info(
            f"FeaturizeProteinCategorical: num_aa_types={self.num_aa_types}, "
            f"use_sidechain={use_sidechain}"
        )

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert protein residues to categorical indices.

        Args:
            data: Data dictionary with 'protein' key

        Returns:
            Data with protein AA type features and optionally sidechain atoms
        """
        if 'protein' not in data or not data['protein']:
            logger.warning("No protein data found, skipping featurization")
            return data

        protein = data['protein']

        # Handle sidechain mode
        if self.use_sidechain:
            if 'pos_heavyatom' in protein and 'amino_acid' in protein:
                # Already has sidechain representation
                num_res = len(protein['amino_acid'])
                protein['aa_type'] = protein['amino_acid'].astype(np.int64)
                protein['protein_flag'] = np.ones(num_res, dtype=np.bool_)
                logger.debug(f"Using sidechain representation for {num_res} residues")
            else:
                # Fall back to atom-level
                logger.warning(
                    "Sidechain data not available, falling back to atom-level. "
                    "Use protein parser with include_sidechain=True"
                )
                return self._featurize_atom_level(protein, data)

        elif self.use_residue_level:
            # Residue-level encoding (backbone only)
            if 'amino_acid' in protein:
                num_res = len(protein['amino_acid'])
                protein['aa_type'] = protein['amino_acid'].astype(np.int64)
                protein['protein_flag'] = np.ones(num_res, dtype=np.bool_)
                logger.debug(f"Featurized {num_res} residues (residue-level)")
            else:
                logger.warning("No amino_acid field found, falling back to atom-level")
                return self._featurize_atom_level(protein, data)

        else:
            # Atom-level encoding (default)
            return self._featurize_atom_level(protein, data)

        return data

    def _featurize_atom_level(
        self,
        protein: Dict[str, Any],
        data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Featurize protein at atom level."""
        atom_to_aa_type = protein.get('atom_to_aa_type')

        if atom_to_aa_type is None:
            logger.warning("No atom_to_aa_type found in protein")
            return data

        # Convert to numpy if needed
        if isinstance(atom_to_aa_type, torch.Tensor):
            atom_to_aa_type = atom_to_aa_type.cpu().numpy()
        elif not isinstance(atom_to_aa_type, np.ndarray):
            atom_to_aa_type = np.array(atom_to_aa_type)

        # Store as categorical indices (already in 0-20 range from parser)
        protein['aa_type'] = atom_to_aa_type.astype(np.int64)

        # Add flag indicating this is protein
        num_atoms = len(atom_to_aa_type)
        protein['protein_flag'] = np.ones(num_atoms, dtype=np.bool_)

        logger.debug(f"Featurized {num_atoms} protein atoms (atom-level)")

        return data

    def __repr__(self) -> str:
        return f"FeaturizeProteinCategorical(num_aa_types={self.num_aa_types})"


@register_transform('merge_protein_ligand_categorical')
class MergeProteinLigandCategorical(BaseTransform):
    """
    Merge protein and ligand into single graph with categorical features.

    Creates unified node features where:
    - Protein atoms have aa_type as categorical index
    - Ligand atoms have atom_type as categorical index

    Note: These are in different spaces (AA types vs atom types)
    so they need separate embeddings in the model.

    Example:
        >>> transform = MergeProteinLigandCategorical()
        >>> data = transform(data)
        >>> data['protein_element']  # Merged protein atoms
        >>> data['ligand_element']   # Merged ligand atoms
    """

    def __init__(self):
        super().__init__()

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge protein and ligand data.

        Args:
            data: Data with 'protein' and 'ligand' keys

        Returns:
            Data with merged node features
        """
        protein = data.get('protein', {})
        ligand = data.get('ligand', {})

        # For now, keep protein and ligand separate
        # The model will handle them with separate embeddings

        # Just ensure we have the right keys
        if protein and 'aa_type' in protein:
            data['protein_aa_type'] = protein['aa_type']
            data['protein_pos'] = protein.get('pos')
            data['protein_element'] = protein.get('element')

        if ligand and 'atom_type' in ligand:
            data['ligand_atom_type'] = ligand['atom_type']
            data['ligand_pos'] = ligand.get('pos')
            data['ligand_element'] = ligand.get('element')

        logger.debug("Merged protein and ligand with categorical features")

        return data

    def __repr__(self) -> str:
        return "MergeProteinLigandCategorical()"


@register_transform('cap_protein_pocket')
class CapProteinPocket(BaseTransform):
    """Restrict the protein to the binding pocket around the ligand.

    Protein pockets in CrossDocked range up to ~1000 atoms; the dense SE(3)
    attention pads every graph in a batch to the largest pocket, so a single large
    pocket blows up memory (OOM). This keeps all protein atoms within ``radius`` A of
    ANY ligand atom (so the full binding site is retained — minimal accuracy impact),
    hard-capped at ``max_atoms`` nearest atoms as a memory safeguard. All ligand
    atoms are kept; every per-atom protein field is subset consistently so downstream
    masks/counts stay aligned.
    """

    def __init__(self, radius: float = 10.0, max_atoms: int = 256):
        self.radius = radius
        self.max_atoms = max_atoms

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        prot = data.get('protein') if isinstance(data, dict) else None
        lig = data.get('ligand') if isinstance(data, dict) else None
        if not prot or not lig or 'pos' not in prot or 'pos' not in lig:
            return data
        ppos = prot['pos']
        n = ppos.shape[0]
        ppos_t = (ppos if torch.is_tensor(ppos) else torch.as_tensor(ppos)).float()
        lpos_t = (lig['pos'] if torch.is_tensor(lig['pos']) else torch.as_tensor(lig['pos'])).float()
        # minimum distance from each protein atom to ANY ligand atom
        dmin = torch.cdist(ppos_t, lpos_t).min(dim=1).values  # [n]
        within = (dmin <= self.radius).nonzero(as_tuple=True)[0]
        if within.numel() == 0:                                # degenerate: keep nearest
            within = torch.topk(dmin, min(self.max_atoms, n), largest=False).indices
        elif within.numel() > self.max_atoms:                  # safeguard: nearest max_atoms
            within = torch.topk(dmin, self.max_atoms, largest=False).indices
        if within.numel() == n:                                # nothing to drop
            return data
        keep = torch.sort(within).values
        keep_list = keep.tolist()
        for k, v in list(prot.items()):
            if torch.is_tensor(v) and v.shape[0] == n:
                prot[k] = v[keep]
            elif isinstance(v, list) and len(v) == n:
                prot[k] = [v[i] for i in keep_list]
        return data

    def __repr__(self) -> str:
        return f"CapProteinPocket(radius={self.radius}, max_atoms={self.max_atoms})"
