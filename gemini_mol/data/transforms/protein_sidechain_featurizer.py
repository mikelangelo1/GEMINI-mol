"""
Protein sidechain and torsion angle featurization transforms.

Provides transforms for protein feature engineering including:
- Sidechain heavy atom representation (15 atoms per residue)
- Chi angle features (sidechain torsion angles)
- Phi/Psi angle features (backbone torsion angles)

"""

import numpy as np
from typing import Dict, Any, Optional
import logging

from ._base import BaseTransform, register_transform

logger = logging.getLogger(__name__)


@register_transform('featurize_protein_sidechain')
class FeaturizeProteinSidechain(BaseTransform):
    """
    Featurize protein with full sidechain heavy atom representation.

    This transform uses the structured 15-atom per residue representation
    where each residue has fixed-size arrays for positions, masks, and
    element types. This is richer than element types alone.

    Features:
        - pos_heavyatom: (num_res, 15, 3) - All heavy atom positions
        - mask_heavyatom: (num_res, 15) - Bool mask for present atoms
        - element_heavyatom: (num_res, 15) - Atomic numbers
        - amino_acid: (num_res,) - Amino acid types

    Args:
        use_atom_level: If True, also keep atom-level representation
        center_protein: If True, center protein at origin
        normalize_positions: If True, normalize positions to [-1, 1]
    """

    def __init__(
        self,
        use_atom_level: bool = False,
        center_protein: bool = False,
        normalize_positions: bool = False,
    ):
        super().__init__()
        self.use_atom_level = use_atom_level
        self.center_protein = center_protein
        self.normalize_positions = normalize_positions

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Transform protein data to include sidechain heavy atom features.

        Args:
            data: Data dictionary with 'protein' key containing parsed protein

        Returns:
            Modified data dictionary with sidechain features
        """
        protein = data['protein']

        # Check if protein already has sidechain features
        if 'pos_heavyatom' not in protein:
            # Need to extract from parser if available
            logger.debug("Extracting sidechain heavy atoms from protein data")

            # Try to reconstruct and extract
            if 'element' in protein and 'pos' in protein:
                # Atom-level data available - need to convert to residue-level
                protein = self._extract_sidechain_from_atoms(protein)
            else:
                raise ValueError(
                    "Protein data must have either pos_heavyatom or atom-level data"
                )

        # Center protein if requested
        if self.center_protein:
            protein = self._center_protein(protein)

        # Normalize positions if requested
        if self.normalize_positions:
            protein = self._normalize_positions(protein)

        # Update protein in data
        data['protein'] = protein

        return data
    
    # TODO: implement this function properly

    def _extract_sidechain_from_atoms(
        self,
        protein: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Extract sidechain heavy atoms from atom-level protein data.

        This reconstructs the residue-level representation from atom positions.
        Requires protein_constants module.
        """
        try:
            from ..protein_constants import (
                get_heavy_atom_names,
                get_heavy_atom_elements,
                get_aa_from_name,
                MAX_NUM_HEAVY_ATOMS,
                AA_NAME_TO_NUMBER,
            )
        except ImportError:
            raise ImportError(
                "protein_constants module required for sidechain extraction"
            )

        # Group atoms by residue
        # This is simplified - in production might need residue IDs
        # For now, assume we have 'atom_to_aa_type' to group atoms
        if 'atom_to_aa_type' not in protein:
            raise ValueError(
                "Atom-level protein data must have 'atom_to_aa_type' field"
            )

        # This is a placeholder - actual implementation would need residue grouping
        # For now, just log a warning
        logger.warning(
            "Sidechain extraction from atom-level data not fully implemented. "
            "Please use protein parser with include_sidechain=True"
        )

        return protein

    def _center_protein(self, protein: Dict[str, Any]) -> Dict[str, Any]:
        """Center protein at origin using center of mass."""
        if 'pos_heavyatom' in protein:
            pos = protein['pos_heavyatom']  # (num_res, 15, 3)
            mask = protein['mask_heavyatom']  # (num_res, 15)

            # Compute center of mass (weighted by mask)
            masked_pos = pos * mask[..., None]  # Apply mask
            total_mass = mask.sum()
            if total_mass > 0:
                center = masked_pos.sum(axis=(0, 1)) / total_mass
                protein['pos_heavyatom'] = pos - center
        elif 'center_of_mass' in protein:
            # Fallback to backbone-only centering
            com = np.array(protein['center_of_mass'])
            center = com.mean(axis=0)
            if 'pos_CA' in protein:
                protein['pos_CA'] = protein['pos_CA'] - center
                protein['pos_C'] = protein['pos_C'] - center
                protein['pos_N'] = protein['pos_N'] - center
                protein['pos_O'] = protein['pos_O'] - center
                protein['center_of_mass'] = com - center

        return protein

    def _normalize_positions(self, protein: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize positions to [-1, 1] range."""
        if 'pos_heavyatom' in protein:
            pos = protein['pos_heavyatom']  # (num_res, 15, 3)
            mask = protein['mask_heavyatom']  # (num_res, 15)

            # Get bounding box of masked positions
            masked_pos = pos[mask]
            if len(masked_pos) > 0:
                pos_min = masked_pos.min(axis=0)
                pos_max = masked_pos.max(axis=0)
                scale = (pos_max - pos_min).max()
                if scale > 0:
                    protein['pos_heavyatom'] = (pos - pos_min) / scale * 2 - 1

        return protein


@register_transform('featurize_protein_torsion')
class FeaturizeProteinTorsion(BaseTransform):
    """
    Add torsion angle features to protein representation.

    Extracts and adds chi (sidechain) and phi/psi (backbone) torsion angles
    as geometric features. These are SE3-invariant and critical for encoding
    protein conformation.

    Features added:
        - chi: (num_res, 4) - Sidechain chi angles in radians
        - chi_mask: (num_res, 4) - Bool mask for present chi angles
        - phi: (num_res,) - Backbone phi angles
        - psi: (num_res,) - Backbone psi angles
        - phi_mask, psi_mask: Bool masks

    Args:
        use_chi_alt: If True, include alternate chi angles for pi-periodic residues
        use_sin_cos: If True, encode angles as (sin, cos) pairs for periodicity
    """

    def __init__(
        self,
        use_chi_alt: bool = False,
        use_sin_cos: bool = True,
    ):
        super().__init__()
        self.use_chi_alt = use_chi_alt
        self.use_sin_cos = use_sin_cos

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Transform protein data to include torsion angle features.

        Args:
            data: Data dictionary with 'protein' key

        Returns:
            Modified data dictionary with torsion angle features
        """
        protein = data['protein']

        # Check if protein already has torsion angles
        if 'chi' not in protein or 'phi' not in protein:
            logger.debug("Torsion angles not found - attempting extraction")
            # Cannot extract without BioPython - require pre-computation
            raise ValueError(
                "Protein data must have torsion angles pre-computed. "
                "Use protein parser with include_torsion=True"
            )

        # Encode angles as sin/cos if requested
        if self.use_sin_cos:
            protein = self._encode_angles_sincos(protein)

        # Add alternate chi angles if requested
        if self.use_chi_alt and 'chi_alt' in protein:
            if self.use_sin_cos:
                protein = self._encode_chi_alt_sincos(protein)

        data['protein'] = protein
        return data

    def _encode_angles_sincos(self, protein: Dict[str, Any]) -> Dict[str, Any]:
        """
        Encode torsion angles as (sin, cos) pairs for periodicity.

        This is better for neural networks than raw angles.
        """
        # Chi angles
        if 'chi' in protein:
            chi = protein['chi']  # (num_res, 4)
            protein['chi_sin'] = np.sin(chi)
            protein['chi_cos'] = np.cos(chi)

        # Phi angles
        if 'phi' in protein:
            phi = protein['phi']  # (num_res,)
            protein['phi_sin'] = np.sin(phi)
            protein['phi_cos'] = np.cos(phi)

        # Psi angles
        if 'psi' in protein:
            psi = protein['psi']  # (num_res,)
            protein['psi_sin'] = np.sin(psi)
            protein['psi_cos'] = np.cos(psi)

        return protein

    def _encode_chi_alt_sincos(self, protein: Dict[str, Any]) -> Dict[str, Any]:
        """Encode alternate chi angles as sin/cos."""
        if 'chi_alt' in protein:
            chi_alt = protein['chi_alt']  # (num_res, 4)
            protein['chi_alt_sin'] = np.sin(chi_alt)
            protein['chi_alt_cos'] = np.cos(chi_alt)

        return protein


@register_transform('featurize_protein_complete')
class FeaturizeProteinComplete(BaseTransform):
    """
    Full protein featurization with sidechains and torsion angles.

    Combines sidechain heavy atom representation with torsion angle features
    for the most comprehensive protein encoding.

    Args:
        center_protein: If True, center protein at origin
        normalize_positions: If True, normalize to [-1, 1]
        use_sin_cos_angles: If True, encode angles as (sin, cos)
        use_chi_alt: If True, include alternate chi angles
    """

    def __init__(
        self,
        center_protein: bool = True,
        normalize_positions: bool = False,
        use_sin_cos_angles: bool = True,
        use_chi_alt: bool = False,
    ):
        super().__init__()
        self.sidechain_transform = FeaturizeProteinSidechain(
            center_protein=center_protein,
            normalize_positions=normalize_positions,
        )
        self.torsion_transform = FeaturizeProteinTorsion(
            use_chi_alt=use_chi_alt,
            use_sin_cos=use_sin_cos_angles,
        )

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply complete protein featurization.

        Args:
            data: Data dictionary with 'protein' key

        Returns:
            Data with both sidechain and torsion features
        """
        # Apply sidechain featurization
        data = self.sidechain_transform(data)

        # Apply torsion angle featurization
        try:
            data = self.torsion_transform(data)
        except ValueError as e:
            logger.warning(f"Torsion angles not available: {e}")
            # Continue without torsion angles

        return data


__all__ = [
    'FeaturizeProteinSidechain',
    'FeaturizeProteinTorsion',
    'FeaturizeProteinComplete',
]
