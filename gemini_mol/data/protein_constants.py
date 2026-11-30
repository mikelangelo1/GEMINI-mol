"""
Protein structure constants for amino acid residues.

Defines canonical atom arrangements, torsion angle definitions, and
heavy atom positions for all 20 standard amino acids.

Constants include:
- Heavy atom names (up to 15 per residue)
- Chi angle definitions (sidechain torsion angles)
- Backbone atom indices
- Periodic symmetry information
"""

from enum import IntEnum
from typing import Dict, List, Tuple
import numpy as np


# Standard amino acids (20 + unknown)
class AA(IntEnum):
    """Amino acid type enumeration (matches standard encoding)."""
    ALA = 0
    ARG = 1
    ASN = 2
    ASP = 3
    CYS = 4
    GLN = 5
    GLU = 6
    GLY = 7
    HIS = 8
    ILE = 9
    LEU = 10
    LYS = 11
    MET = 12
    PHE = 13
    PRO = 14
    SER = 15
    THR = 16
    TRP = 17
    TYR = 18
    VAL = 19
    UNK = 20  # Unknown/non-standard


# Maximum number of heavy atoms per residue (including backbone)
MAX_NUM_HEAVY_ATOMS = 15


class BBHeavyAtom(IntEnum):
    """Backbone heavy atom indices in the 15-atom array."""
    N = 0
    CA = 1
    C = 2
    O = 3
    CB = 4  # First sidechain atom (except GLY)


# Mapping from amino acid type to heavy atom names
# Each residue has up to 15 heavy atom positions (ordered)
# Empty strings indicate unused positions
RESTYPE_TO_HEAVY_ATOM_NAMES: Dict[AA, List[str]] = {
    AA.ALA: ['N', 'CA', 'C', 'O', 'CB', '', '', '', '', '', '', '', '', '', ''],
    AA.ARG: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'NE', 'CZ', 'NH1', 'NH2', '', '', '', ''],
    AA.ASN: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'OD1', 'ND2', '', '', '', '', '', '', ''],
    AA.ASP: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'OD1', 'OD2', '', '', '', '', '', '', ''],
    AA.CYS: ['N', 'CA', 'C', 'O', 'CB', 'SG', '', '', '', '', '', '', '', '', ''],
    AA.GLN: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'OE1', 'NE2', '', '', '', '', '', ''],
    AA.GLU: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'OE1', 'OE2', '', '', '', '', '', ''],
    AA.GLY: ['N', 'CA', 'C', 'O', '', '', '', '', '', '', '', '', '', '', ''],  # No CB
    AA.HIS: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'ND1', 'CD2', 'CE1', 'NE2', '', '', '', '', ''],
    AA.ILE: ['N', 'CA', 'C', 'O', 'CB', 'CG1', 'CG2', 'CD1', '', '', '', '', '', '', ''],
    AA.LEU: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD1', 'CD2', '', '', '', '', '', '', ''],
    AA.LYS: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'CE', 'NZ', '', '', '', '', '', ''],
    AA.MET: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'SD', 'CE', '', '', '', '', '', '', ''],
    AA.PHE: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ', '', '', '', ''],
    AA.PRO: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', '', '', '', '', '', '', '', ''],
    AA.SER: ['N', 'CA', 'C', 'O', 'CB', 'OG', '', '', '', '', '', '', '', '', ''],
    AA.THR: ['N', 'CA', 'C', 'O', 'CB', 'OG1', 'CG2', '', '', '', '', '', '', '', ''],
    AA.TRP: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD1', 'CD2', 'NE1', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2', ''],
    AA.TYR: ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ', 'OH', '', '', ''],
    AA.VAL: ['N', 'CA', 'C', 'O', 'CB', 'CG1', 'CG2', '', '', '', '', '', '', '', ''],
    AA.UNK: ['N', 'CA', 'C', 'O', '', '', '', '', '', '', '', '', '', '', ''],  # Unknown - backbone only
}


# Element types for each heavy atom position
# Maps to periodic table atomic numbers
RESTYPE_TO_HEAVY_ATOM_ELEMENTS: Dict[AA, List[int]] = {
    # Format: [N, CA, C, O, CB, ...] with atomic numbers
    AA.ALA: [7, 6, 6, 8, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    AA.ARG: [7, 6, 6, 8, 6, 6, 6, 7, 6, 7, 7, 0, 0, 0, 0],
    AA.ASN: [7, 6, 6, 8, 6, 6, 8, 7, 0, 0, 0, 0, 0, 0, 0],
    AA.ASP: [7, 6, 6, 8, 6, 6, 8, 8, 0, 0, 0, 0, 0, 0, 0],
    AA.CYS: [7, 6, 6, 8, 6, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    AA.GLN: [7, 6, 6, 8, 6, 6, 6, 8, 7, 0, 0, 0, 0, 0, 0],
    AA.GLU: [7, 6, 6, 8, 6, 6, 6, 8, 8, 0, 0, 0, 0, 0, 0],
    AA.GLY: [7, 6, 6, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    AA.HIS: [7, 6, 6, 8, 6, 6, 7, 6, 6, 7, 0, 0, 0, 0, 0],
    AA.ILE: [7, 6, 6, 8, 6, 6, 6, 6, 0, 0, 0, 0, 0, 0, 0],
    AA.LEU: [7, 6, 6, 8, 6, 6, 6, 6, 0, 0, 0, 0, 0, 0, 0],
    AA.LYS: [7, 6, 6, 8, 6, 6, 6, 6, 7, 0, 0, 0, 0, 0, 0],
    AA.MET: [7, 6, 6, 8, 6, 6, 16, 6, 0, 0, 0, 0, 0, 0, 0],
    AA.PHE: [7, 6, 6, 8, 6, 6, 6, 6, 6, 6, 6, 0, 0, 0, 0],
    AA.PRO: [7, 6, 6, 8, 6, 6, 6, 0, 0, 0, 0, 0, 0, 0, 0],
    AA.SER: [7, 6, 6, 8, 6, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    AA.THR: [7, 6, 6, 8, 6, 8, 6, 0, 0, 0, 0, 0, 0, 0, 0],
    AA.TRP: [7, 6, 6, 8, 6, 6, 6, 6, 7, 6, 6, 6, 6, 6, 0],
    AA.TYR: [7, 6, 6, 8, 6, 6, 6, 6, 6, 6, 6, 8, 0, 0, 0],
    AA.VAL: [7, 6, 6, 8, 6, 6, 6, 0, 0, 0, 0, 0, 0, 0, 0],
    AA.UNK: [7, 6, 6, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
}


# Chi angle definitions: which atoms define each sidechain torsion angle
# Format: [[N, CA, CB, CG], [CA, CB, CG, CD], ...]
# Empty list means no chi angles (e.g., ALA, GLY)
CHI_ANGLES_ATOMS: Dict[AA, List[List[str]]] = {
    AA.ALA: [],  # No sidechain torsion
    AA.ARG: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'CD'],  # chi2
        ['CB', 'CG', 'CD', 'NE'],  # chi3
        ['CG', 'CD', 'NE', 'CZ']   # chi4
    ],
    AA.ASN: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'OD1']  # chi2
    ],
    AA.ASP: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'OD1']  # chi2
    ],
    AA.CYS: [
        ['N', 'CA', 'CB', 'SG']    # chi1
    ],
    AA.GLN: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'CD'],  # chi2
        ['CB', 'CG', 'CD', 'OE1']  # chi3
    ],
    AA.GLU: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'CD'],  # chi2
        ['CB', 'CG', 'CD', 'OE1']  # chi3
    ],
    AA.GLY: [],  # No sidechain
    AA.HIS: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'ND1']  # chi2
    ],
    AA.ILE: [
        ['N', 'CA', 'CB', 'CG1'],  # chi1
        ['CA', 'CB', 'CG1', 'CD1'] # chi2
    ],
    AA.LEU: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'CD1']  # chi2
    ],
    AA.LYS: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'CD'],  # chi2
        ['CB', 'CG', 'CD', 'CE'],  # chi3
        ['CG', 'CD', 'CE', 'NZ']   # chi4
    ],
    AA.MET: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'SD'],  # chi2
        ['CB', 'CG', 'SD', 'CE']   # chi3
    ],
    AA.PHE: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'CD1']  # chi2
    ],
    AA.PRO: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'CD']   # chi2
    ],
    AA.SER: [
        ['N', 'CA', 'CB', 'OG']    # chi1
    ],
    AA.THR: [
        ['N', 'CA', 'CB', 'OG1']   # chi1
    ],
    AA.TRP: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'CD1']  # chi2
    ],
    AA.TYR: [
        ['N', 'CA', 'CB', 'CG'],   # chi1
        ['CA', 'CB', 'CG', 'CD1']  # chi2
    ],
    AA.VAL: [
        ['N', 'CA', 'CB', 'CG1']   # chi1
    ],
    AA.UNK: [],  # Unknown
}


# Pi-periodic chi angles (e.g., aromatic rings have 180° symmetry)
# Format: [chi1_is_pi_periodic, chi2_is_pi_periodic, ...]
CHI_PI_PERIODIC: Dict[AA, List[bool]] = {
    AA.ALA: [],
    AA.ARG: [False, False, False, False],
    AA.ASN: [False, False],
    AA.ASP: [False, True],   # chi2 is pi-periodic (carboxyl)
    AA.CYS: [False],
    AA.GLN: [False, False, False],
    AA.GLU: [False, False, True],  # chi3 is pi-periodic
    AA.GLY: [],
    AA.HIS: [False, False],
    AA.ILE: [False, False],
    AA.LEU: [False, False],
    AA.LYS: [False, False, False, False],
    AA.MET: [False, False, False],
    AA.PHE: [False, True],   # chi2 is pi-periodic (aromatic ring)
    AA.PRO: [False, False],
    AA.SER: [False],
    AA.THR: [False],
    AA.TRP: [False, False],
    AA.TYR: [False, True],   # chi2 is pi-periodic (aromatic ring)
    AA.VAL: [False],
    AA.UNK: [],
}


# Non-standard residue name substitutions
# Maps non-standard PDB residue names to standard ones
NON_STANDARD_SUBSTITUTIONS: Dict[str, str] = {
    '2AS': 'ASP', '3AH': 'HIS', '5HP': 'GLU', 'ACL': 'ARG', 'AGM': 'ARG',
    'AIB': 'ALA', 'ALM': 'ALA', 'ALO': 'THR', 'ALY': 'LYS', 'ARM': 'ARG',
    'ASA': 'ASP', 'ASB': 'ASP', 'ASK': 'ASP', 'ASL': 'ASP', 'ASQ': 'ASP',
    'AYA': 'ALA', 'BCS': 'CYS', 'BHD': 'ASP', 'BMT': 'THR', 'BNN': 'ALA',
    'BUC': 'CYS', 'BUG': 'LEU', 'C5C': 'CYS', 'C6C': 'CYS', 'CAS': 'CYS',
    'CCS': 'CYS', 'CEA': 'CYS', 'CGU': 'GLU', 'CHG': 'ALA', 'CLE': 'LEU',
    'CME': 'CYS', 'CSD': 'ALA', 'CSO': 'CYS', 'CSP': 'CYS', 'CSS': 'CYS',
    'CSW': 'CYS', 'CSX': 'CYS', 'CXM': 'MET', 'CY1': 'CYS', 'CY3': 'CYS',
    'CYG': 'CYS', 'CYM': 'CYS', 'CYQ': 'CYS', 'DAH': 'PHE', 'DAL': 'ALA',
    'DAR': 'ARG', 'DAS': 'ASP', 'DCY': 'CYS', 'DGL': 'GLU', 'DGN': 'GLN',
    'DHA': 'ALA', 'DHI': 'HIS', 'DIL': 'ILE', 'DIV': 'VAL', 'DLE': 'LEU',
    'DLY': 'LYS', 'DNP': 'ALA', 'DPN': 'PHE', 'DPR': 'PRO', 'DSN': 'SER',
    'DSP': 'ASP', 'DTH': 'THR', 'DTR': 'TRP', 'DTY': 'TYR', 'DVA': 'VAL',
    'EFC': 'CYS', 'FLA': 'ALA', 'FME': 'MET', 'GGL': 'GLU', 'GL3': 'GLY',
    'GLZ': 'GLY', 'GMA': 'GLU', 'GSC': 'GLY', 'HAC': 'ALA', 'HAR': 'ARG',
    'HIC': 'HIS', 'HIP': 'HIS', 'HMR': 'ARG', 'HPQ': 'PHE', 'HTR': 'TRP',
    'HYP': 'PRO', 'IAS': 'ASP', 'IIL': 'ILE', 'IYR': 'TYR', 'KCX': 'LYS',
    'LLP': 'LYS', 'LLY': 'LYS', 'LTR': 'TRP', 'LYM': 'LYS', 'LYZ': 'LYS',
    'MAA': 'ALA', 'MEN': 'ASN', 'MHS': 'HIS', 'MIS': 'SER', 'MLE': 'LEU',
    'MPQ': 'GLY', 'MSA': 'GLY', 'MSE': 'MET', 'MVA': 'VAL', 'NEM': 'HIS',
    'NEP': 'HIS', 'NLE': 'LEU', 'NLN': 'LEU', 'NLP': 'LEU', 'NMC': 'GLY',
    'OAS': 'SER', 'OCS': 'CYS', 'OMT': 'MET', 'PAQ': 'TYR', 'PCA': 'GLU',
    'PEC': 'CYS', 'PHI': 'PHE', 'PHL': 'PHE', 'PR3': 'CYS', 'PRR': 'ALA',
    'PTR': 'TYR', 'PYX': 'CYS', 'SAC': 'SER', 'SAR': 'GLY', 'SCH': 'CYS',
    'SCS': 'CYS', 'SCY': 'CYS', 'SEL': 'SER', 'SEP': 'SER', 'SET': 'SER',
    'SHC': 'CYS', 'SHR': 'LYS', 'SMC': 'CYS', 'SOC': 'CYS', 'STY': 'TYR',
    'SVA': 'SER', 'TIH': 'ALA', 'TPL': 'TRP', 'TPO': 'THR', 'TPQ': 'ALA',
    'TRG': 'LYS', 'TRO': 'TRP', 'TYB': 'TYR', 'TYI': 'TYR', 'TYQ': 'TYR',
    'TYS': 'TYR', 'TYY': 'TYR',
}


# 3-letter amino acid names to type numbers
AA_NAME_TO_NUMBER: Dict[str, int] = {
    'ALA': 0, 'ARG': 1, 'ASN': 2, 'ASP': 3, 'CYS': 4,
    'GLN': 5, 'GLU': 6, 'GLY': 7, 'HIS': 8, 'ILE': 9,
    'LEU': 10, 'LYS': 11, 'MET': 12, 'PHE': 13, 'PRO': 14,
    'SER': 15, 'THR': 16, 'TRP': 17, 'TYR': 18, 'VAL': 19,
    'UNK': 20
}

# Add non-standard residue mappings
for nonstandard, standard in NON_STANDARD_SUBSTITUTIONS.items():
    AA_NAME_TO_NUMBER[nonstandard] = AA_NAME_TO_NUMBER[standard]


# Backbone atom names
BACKBONE_ATOM_NAMES = {'N', 'CA', 'C', 'O'}


def get_aa_from_name(resname: str) -> AA:
    """
    Convert 3-letter residue name to AA enum.

    Args:
        resname: 3-letter residue code (e.g., 'ALA', 'GLY')

    Returns:
        AA enum value (UNK if not recognized)
    """
    aa_num = AA_NAME_TO_NUMBER.get(resname, 20)
    return AA(aa_num)


def get_heavy_atom_names(aa_type: AA) -> List[str]:
    """
    Get list of heavy atom names for an amino acid type.

    Args:
        aa_type: AA enum value

    Returns:
        List of up to 15 atom names (empty strings for unused positions)
    """
    return RESTYPE_TO_HEAVY_ATOM_NAMES[aa_type]


def get_heavy_atom_elements(aa_type: AA) -> List[int]:
    """
    Get list of atomic numbers for heavy atoms.

    Args:
        aa_type: AA enum value

    Returns:
        List of up to 15 atomic numbers (0 for unused positions)
    """
    return RESTYPE_TO_HEAVY_ATOM_ELEMENTS[aa_type]


def get_chi_angle_definitions(aa_type: AA) -> List[List[str]]:
    """
    Get chi angle definitions for an amino acid.

    Args:
        aa_type: AA enum value

    Returns:
        List of chi angle definitions, each as 4-atom list
    """
    return CHI_ANGLES_ATOMS[aa_type]


def get_num_chi_angles(aa_type: AA) -> int:
    """
    Get number of chi angles for an amino acid.

    Args:
        aa_type: AA enum value

    Returns:
        Number of chi angles (0-4)
    """
    return len(CHI_ANGLES_ATOMS[aa_type])


def is_chi_pi_periodic(aa_type: AA, chi_index: int) -> bool:
    """
    Check if a chi angle has pi-periodicity (180° symmetry).

    Args:
        aa_type: AA enum value
        chi_index: Chi angle index (0-3 for chi1-chi4)

    Returns:
        True if chi angle is pi-periodic
    """
    chi_flags = CHI_PI_PERIODIC.get(aa_type, [])
    if chi_index < len(chi_flags):
        return chi_flags[chi_index]
    return False


# Export key constants
__all__ = [
    'AA',
    'BBHeavyAtom',
    'MAX_NUM_HEAVY_ATOMS',
    'RESTYPE_TO_HEAVY_ATOM_NAMES',
    'RESTYPE_TO_HEAVY_ATOM_ELEMENTS',
    'CHI_ANGLES_ATOMS',
    'CHI_PI_PERIODIC',
    'NON_STANDARD_SUBSTITUTIONS',
    'AA_NAME_TO_NUMBER',
    'BACKBONE_ATOM_NAMES',
    'get_aa_from_name',
    'get_heavy_atom_names',
    'get_heavy_atom_elements',
    'get_chi_angle_definitions',
    'get_num_chi_angles',
    'is_chi_pi_periodic',
]
