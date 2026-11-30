"""
Torsion angle computation for protein structures.

Computes chi (sidechain), phi, psi, and omega (backbone) torsion angles
using BioPython's internal coordinate system.
"""

import numpy as np
from typing import Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def get_chi_angles(
    residue,  # Bio.PDB.Residue.Residue
    aa_type: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    Extract chi sidechain torsion angles from a BioPython residue.

    Args:
        residue: BioPython Residue object (must have internal_coord set)
        aa_type: Amino acid type (0-20, from protein_constants.AA)

    Returns:
        Tuple of:
            - chi_angles: (4,) array of chi1-chi4 angles in radians
            - chi_angles_alt: (4,) array of alternate angles (for pi-periodic)
            - chi_mask: (4,) bool array indicating which chi angles exist
            - chi_complete: bool, True if all expected chi angles present
    """
    try:
        from .protein_constants import (
            get_num_chi_angles,
            is_chi_pi_periodic,
            AA,
        )
    except ImportError:
        logger.error("protein_constants not available")
        return (
            np.zeros(4, dtype=np.float32),
            np.zeros(4, dtype=np.float32),
            np.zeros(4, dtype=bool),
            False
        )

    ic = residue.internal_coord
    chi_angles = np.zeros(4, dtype=np.float32)
    chi_angles_alt = np.zeros(4, dtype=np.float32)
    chi_mask = np.zeros(4, dtype=bool)

    aa_enum = AA(aa_type)
    num_chi = get_num_chi_angles(aa_enum)

    if ic is not None and num_chi > 0:
        for i in range(num_chi):
            angle_name = f'chi{i + 1}'
            angle_deg = ic.get_angle(angle_name)

            if angle_deg is not None:
                angle_rad = np.deg2rad(angle_deg)
                chi_angles[i] = angle_rad
                chi_mask[i] = True

                # Handle pi-periodic symmetry (e.g., aromatic rings)
                if is_chi_pi_periodic(aa_enum, i):
                    # Pi-periodic: angle and angle ± π are equivalent
                    if angle_rad >= 0:
                        chi_angles_alt[i] = angle_rad - np.pi
                    else:
                        chi_angles_alt[i] = angle_rad + np.pi
                else:
                    chi_angles_alt[i] = angle_rad

    chi_complete = (num_chi == chi_mask.sum())

    return chi_angles, chi_angles_alt, chi_mask, chi_complete


def get_backbone_torsions(
    residue  # Bio.PDB.Residue.Residue
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Extract phi, psi, omega backbone torsion angles.

    Args:
        residue: BioPython Residue object (must have internal_coord set)

    Returns:
        Tuple of (phi, psi, omega) in radians, or None if not available
    """
    ic = residue.internal_coord
    if ic is None:
        return None, None, None

    phi = ic.get_angle('phi')
    psi = ic.get_angle('psi')
    omega = ic.get_angle('omega')

    # Convert to radians
    if phi is not None:
        phi = np.deg2rad(phi)
    if psi is not None:
        psi = np.deg2rad(psi)
    if omega is not None:
        omega = np.deg2rad(omega)

    return phi, psi, omega


def extract_torsion_angles_from_pdb(
    pdb_path: str,
    unknown_threshold: float = 1.0,
    max_resseq: Optional[int] = None
) -> Dict[str, np.ndarray]:
    """
    Extract all torsion angles from a PDB file using BioPython.

    Relies on BioPython's
    internal coordinate system for automatic torsion angle computation.

    Args:
        pdb_path: Path to PDB file
        unknown_threshold: Max fraction of unknown residues to allow
        max_resseq: Optional maximum residue sequence number to process

    Returns:
        Dictionary with:
            - chi: (num_res, 4) chi angles in radians
            - chi_alt: (num_res, 4) alternate chi angles
            - chi_mask: (num_res, 4) bool mask
            - chi_complete: (num_res,) bool whether all chi present
            - phi: (num_res,) phi angles in radians
            - phi_mask: (num_res,) bool mask
            - psi: (num_res,) psi angles in radians
            - psi_mask: (num_res,) bool mask
            - omega: (num_res,) omega angles in radians
            - omega_mask: (num_res,) bool mask
            - amino_acid: (num_res,) amino acid types

    Raises:
        ImportError: If BioPython not available
        ValueError: If parsing fails
    """
    try:
        from Bio.PDB import PDBParser, Selection
    except ImportError:
        raise ImportError(
            "BioPython is required for torsion angle extraction. "
            "Install with: conda install -c conda-forge biopython"
        )

    try:
        from .protein_constants import get_aa_from_name, AA
    except ImportError:
        raise ImportError("protein_constants module required")

    parser = PDBParser(QUIET=True)

    # Parse structure
    try:
        structure = parser.get_structure('protein', pdb_path)
        model = structure[0]  # Use first model only
    except Exception as e:
        raise ValueError(f"Failed to parse PDB file: {e}")

    # Process chains
    chains = Selection.unfold_entities(model, 'C')
    chains.sort(key=lambda c: c.get_id())

    # Storage for results
    chi_list = []
    chi_alt_list = []
    chi_mask_list = []
    chi_complete_list = []
    phi_list = []
    phi_mask_list = []
    psi_list = []
    psi_mask_list = []
    omega_list = []
    omega_mask_list = []
    aa_list = []

    count_aa = 0
    count_unk = 0

    for chain in chains:
        # Compute internal coordinates (torsion angles)
        try:
            chain.atom_to_internal_coordinates()
        except Exception as e:
            logger.warning(f"Failed to compute internal coordinates for chain {chain.get_id()}: {e}")
            continue

        residues = Selection.unfold_entities(chain, 'R')
        residues.sort(key=lambda res: (res.get_id()[1], res.get_id()[2]))

        for res in residues:
            resseq_this = int(res.get_id()[1])
            if max_resseq is not None and resseq_this > max_resseq:
                continue

            resname = res.get_resname()
            aa_type = get_aa_from_name(resname)

            # Skip non-amino acids
            if not AA.is_aa(resname):
                continue

            # Skip if missing backbone atoms
            if not (res.has_id('CA') and res.has_id('C') and res.has_id('N')):
                continue

            count_aa += 1
            if aa_type == AA.UNK:
                count_unk += 1
                continue  # Skip unknown residues

            # Extract chi angles
            chi, chi_alt, chi_mask, chi_complete = get_chi_angles(res, aa_type)
            chi_list.append(chi)
            chi_alt_list.append(chi_alt)
            chi_mask_list.append(chi_mask)
            chi_complete_list.append(chi_complete)

            # Extract backbone torsions
            phi, psi, omega = get_backbone_torsions(res)

            if phi is None:
                phi_list.append(0.0)
                phi_mask_list.append(False)
            else:
                phi_list.append(phi)
                phi_mask_list.append(True)

            if psi is None:
                psi_list.append(0.0)
                psi_mask_list.append(False)
            else:
                psi_list.append(psi)
                psi_mask_list.append(True)

            if omega is None:
                omega_list.append(0.0)
                omega_mask_list.append(False)
            else:
                omega_list.append(omega)
                omega_mask_list.append(True)

            aa_list.append(int(aa_type))

    if len(aa_list) == 0:
        raise ValueError("No valid residues found in PDB file")

    if count_aa > 0 and (count_unk / count_aa) >= unknown_threshold:
        raise ValueError(
            f"Too many unknown residues: {count_unk}/{count_aa} "
            f">= {unknown_threshold}"
        )

    # Convert to arrays
    result = {
        'chi': np.stack(chi_list, axis=0),  # (N, 4)
        'chi_alt': np.stack(chi_alt_list, axis=0),  # (N, 4)
        'chi_mask': np.stack(chi_mask_list, axis=0),  # (N, 4)
        'chi_complete': np.array(chi_complete_list, dtype=bool),  # (N,)
        'phi': np.array(phi_list, dtype=np.float32),  # (N,)
        'phi_mask': np.array(phi_mask_list, dtype=bool),  # (N,)
        'psi': np.array(psi_list, dtype=np.float32),  # (N,)
        'psi_mask': np.array(psi_mask_list, dtype=bool),  # (N,)
        'omega': np.array(omega_list, dtype=np.float32),  # (N,)
        'omega_mask': np.array(omega_mask_list, dtype=bool),  # (N,)
        'amino_acid': np.array(aa_list, dtype=np.int64),  # (N,)
    }

    logger.info(
        f"Extracted torsion angles for {len(aa_list)} residues from {pdb_path}"
    )

    return result


def add_torsion_angles_to_parser(parser):
    """
    Add torsion angle extraction to an existing PDBProteinParser.

    This modifies the parser in-place to extract torsion angles using
    BioPython's internal coordinate system.

    Args:
        parser: PDBProteinParser instance

    Returns:
        Modified parser with torsion angle data added

    Note:
        Requires BioPython and protein_constants module
    """
    try:
        from Bio.PDB import PDBParser, Selection
    except ImportError:
        logger.error("BioPython not available - cannot extract torsion angles")
        return parser

    # Re-parse with BioPython to get internal coordinates
    try:
        biopython_parser = PDBParser(QUIET=True)

        # Parse from the original PDB block
        from io import StringIO
        structure = biopython_parser.get_structure('protein', StringIO(parser.block))
        model = structure[0]

        # Get chains
        chains = Selection.unfold_entities(model, 'C')
        chains.sort(key=lambda c: c.get_id())

        # Initialize lists
        chi_list = []
        chi_alt_list = []
        chi_mask_list = []
        chi_complete_list = []
        phi_list = []
        phi_mask_list = []
        psi_list = []
        psi_mask_list = []

        # Process each chain
        for chain in chains:
            try:
                chain.atom_to_internal_coordinates()
            except:
                logger.warning(f"Failed to compute internal coords for chain {chain.get_id()}")
                continue

            residues = Selection.unfold_entities(chain, 'R')
            residues.sort(key=lambda res: (res.get_id()[1], res.get_id()[2]))

            for res in residues:
                # TODO: Implement better matching with parser residues
                # Match with our parsed residues by position
                # This is simplified - in production might need better matching
                if len(chi_list) >= len(parser.residues):
                    break

                resname = res.get_resname()
                if not res.has_id('CA'):
                    continue

                # Get AA type
                from .protein_constants import get_aa_from_name, AA
                aa_type = get_aa_from_name(resname)
                if aa_type == AA.UNK:
                    continue

                # Extract angles
                chi, chi_alt, chi_mask, chi_complete = get_chi_angles(res, aa_type)
                chi_list.append(chi)
                chi_alt_list.append(chi_alt)
                chi_mask_list.append(chi_mask)
                chi_complete_list.append(chi_complete)

                phi, psi, _ = get_backbone_torsions(res)
                phi_list.append(phi if phi is not None else 0.0)
                phi_mask_list.append(phi is not None)
                psi_list.append(psi if psi is not None else 0.0)
                psi_mask_list.append(psi is not None)

        # Add to parser
        if len(chi_list) > 0:
            parser.chi = chi_list
            parser.chi_alt = chi_alt_list
            parser.chi_mask = chi_mask_list
            parser.chi_complete = chi_complete_list
            parser.phi = phi_list
            parser.phi_mask = phi_mask_list
            parser.psi = psi_list
            parser.psi_mask = psi_mask_list

            logger.debug(f"Added torsion angles for {len(chi_list)} residues")

    except Exception as e:
        logger.warning(f"Failed to extract torsion angles: {e}")

    return parser


__all__ = [
    'get_chi_angles',
    'get_backbone_torsions',
    'extract_torsion_angles_from_pdb',
    'add_torsion_angles_to_parser',
]
