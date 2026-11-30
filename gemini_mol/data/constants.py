"""
Molecular and protein constants for feature encoding.

"""

from typing import Dict, Tuple
from rdkit.Chem.rdchem import BondType, HybridizationType

# Bond Type Constants

BOND_TYPES = {
    BondType.UNSPECIFIED: 0,
    BondType.SINGLE: 1,
    BondType.DOUBLE: 2,
    BondType.TRIPLE: 3,
    BondType.AROMATIC: 4,
}

BOND_NAMES = {v: str(k) for k, v in BOND_TYPES.items()}

# Hybridization Constants

HYBRIDIZATION_TYPES = ['S', 'SP', 'SP2', 'SP3', 'SP3D', 'SP3D2', 'UNSPECIFIED']

HYBRIDIZATION_MAP = {
    HybridizationType.S: 'S',
    HybridizationType.SP: 'SP',
    HybridizationType.SP2: 'SP2',
    HybridizationType.SP3: 'SP3',
    HybridizationType.SP3D: 'SP3D',
    HybridizationType.SP3D2: 'SP3D2',
    HybridizationType.UNSPECIFIED: 'UNSPECIFIED',
    HybridizationType.OTHER: 'UNSPECIFIED',
}

# Atom Type Encodings (Element + Hybridization + Aromaticity)

# Mode 'basic': Only atomic number (8 types)
MAP_ATOM_TYPE_ONLY_TO_INDEX = {
    1: 0,   # H
    6: 1,   # C
    7: 2,   # N
    8: 3,   # O
    9: 4,   # F
    15: 5,  # P
    16: 6,  # S
    17: 7,  # Cl
}

# Mode 'add_aromatic': Element + Aromaticity (13 types)
MAP_ATOM_TYPE_AROMATIC_TO_INDEX = {
    (1, False): 0,   # H, not aromatic
    (6, False): 1,   # C, not aromatic
    (6, True): 2,    # C, aromatic
    (7, False): 3,   # N, not aromatic
    (7, True): 4,    # N, aromatic
    (8, False): 5,   # O, not aromatic
    (8, True): 6,    # O, aromatic
    (9, False): 7,   # F, not aromatic
    (15, False): 8,  # P, not aromatic
    (15, True): 9,   # P, aromatic
    (16, False): 10, # S, not aromatic
    (16, True): 11,  # S, aromatic
    (17, False): 12, # Cl, not aromatic
}

# Mode 'full': Element + Hybridization + Aromaticity (23 types)
MAP_ATOM_TYPE_FULL_TO_INDEX = {
    (1, 'S', False): 0,
    (6, 'SP', False): 1,
    (6, 'SP2', False): 2,
    (6, 'SP2', True): 3,
    (6, 'SP3', False): 4,
    (7, 'SP', False): 5,
    (7, 'SP2', False): 6,
    (7, 'SP2', True): 7,
    (7, 'SP3', False): 8,
    (8, 'SP2', False): 9,
    (8, 'SP2', True): 10,
    (8, 'SP3', False): 11,
    (9, 'SP3', False): 12,
    (15, 'SP2', False): 13,
    (15, 'SP2', True): 14,
    (15, 'SP3', False): 15,
    (15, 'SP3D', False): 16,
    (16, 'SP2', False): 17,
    (16, 'SP2', True): 18,
    (16, 'SP3', False): 19,
    (16, 'SP3D', False): 20,
    (16, 'SP3D2', False): 21,
    (17, 'SP3', False): 22,
}

# Reverse mappings
MAP_INDEX_TO_ATOM_TYPE_ONLY = {v: k for k, v in MAP_ATOM_TYPE_ONLY_TO_INDEX.items()}
MAP_INDEX_TO_ATOM_TYPE_AROMATIC = {v: k for k, v in MAP_ATOM_TYPE_AROMATIC_TO_INDEX.items()}
MAP_INDEX_TO_ATOM_TYPE_FULL = {v: k for k, v in MAP_ATOM_TYPE_FULL_TO_INDEX.items()}

# Number of atom types per mode
NUM_ATOM_TYPES = {
    'basic': len(MAP_ATOM_TYPE_ONLY_TO_INDEX),           # 8
    'add_aromatic': len(MAP_ATOM_TYPE_AROMATIC_TO_INDEX), # 13
    'full': len(MAP_ATOM_TYPE_FULL_TO_INDEX),            # 23
}

# Atom Type Encoding Functions

def get_atom_type_index(
    atomic_num: int,
    hybridization: str,
    is_aromatic: bool,
    mode: str = 'add_aromatic'
) -> int:
    """
    Get atom type index from atomic number, hybridization, and aromaticity.

    Args:
        atomic_num: Atomic number (1-118)
        hybridization: Hybridization type ('S', 'SP', 'SP2', 'SP3', etc.)
        is_aromatic: Whether atom is aromatic
        mode: Encoding mode ('basic', 'add_aromatic', 'full')

    Returns:
        Integer index for this atom type

    Raises:
        ValueError: If atom type not found in mapping
    """
    if mode == 'basic':
        if atomic_num in MAP_ATOM_TYPE_ONLY_TO_INDEX:
            return MAP_ATOM_TYPE_ONLY_TO_INDEX[atomic_num]
        else:
            # Default to most common element for unknown
            return MAP_ATOM_TYPE_ONLY_TO_INDEX[6]  # Carbon

    elif mode == 'add_aromatic':
        key = (atomic_num, is_aromatic)
        if key in MAP_ATOM_TYPE_AROMATIC_TO_INDEX:
            return MAP_ATOM_TYPE_AROMATIC_TO_INDEX[key]
        else:
            # Default to non-aromatic carbon
            return MAP_ATOM_TYPE_AROMATIC_TO_INDEX[(6, False)]

    elif mode == 'full':
        key = (atomic_num, hybridization, is_aromatic)
        if key in MAP_ATOM_TYPE_FULL_TO_INDEX:
            return MAP_ATOM_TYPE_FULL_TO_INDEX[key]
        else:
            # Try without aromaticity
            key_no_arom = (atomic_num, hybridization, False)
            if key_no_arom in MAP_ATOM_TYPE_FULL_TO_INDEX:
                return MAP_ATOM_TYPE_FULL_TO_INDEX[key_no_arom]
            else:
                # Default to SP3 carbon
                return MAP_ATOM_TYPE_FULL_TO_INDEX[(6, 'SP3', False)]

    else:
        raise ValueError(f"Unknown mode: {mode}. Must be 'basic', 'add_aromatic', or 'full'")


def get_atomic_number_from_index(index: int, mode: str = 'add_aromatic') -> int:
    """
    Get atomic number from atom type index.

    Args:
        index: Atom type index
        mode: Encoding mode

    Returns:
        Atomic number
    """
    if mode == 'basic':
        return MAP_INDEX_TO_ATOM_TYPE_ONLY[index]
    elif mode == 'add_aromatic':
        return MAP_INDEX_TO_ATOM_TYPE_AROMATIC[index][0]
    elif mode == 'full':
        return MAP_INDEX_TO_ATOM_TYPE_FULL[index][0]
    else:
        raise ValueError(f"Unknown mode: {mode}")


def is_aromatic_from_index(index: int, mode: str = 'add_aromatic') -> bool:
    """
    Get aromaticity from atom type index.

    Args:
        index: Atom type index
        mode: Encoding mode

    Returns:
        Whether atom is aromatic
    """
    if mode == 'basic':
        return False  # Basic mode doesn't encode aromaticity
    elif mode == 'add_aromatic':
        return MAP_INDEX_TO_ATOM_TYPE_AROMATIC[index][1]
    elif mode == 'full':
        return MAP_INDEX_TO_ATOM_TYPE_FULL[index][2]
    else:
        raise ValueError(f"Unknown mode: {mode}")


# Protein Amino Acid Constants

# 20 standard amino acids + unknown
AA_NAME_TO_SYMBOL = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y',
}

AA_SYMBOL_TO_INDEX = {
    'A': 0, 'C': 1, 'D': 2, 'E': 3, 'F': 4,
    'G': 5, 'H': 6, 'I': 7, 'K': 8, 'L': 9,
    'M': 10, 'N': 11, 'P': 12, 'Q': 13, 'R': 14,
    'S': 15, 'T': 16, 'V': 17, 'W': 18, 'Y': 19,
    'X': 20,  # Unknown
}

AA_NAME_TO_INDEX = {
    k: AA_SYMBOL_TO_INDEX[v] for k, v in AA_NAME_TO_SYMBOL.items()
}
AA_NAME_TO_INDEX['UNK'] = 20  # Unknown

NUM_AA_TYPES = len(AA_SYMBOL_TO_INDEX)  # 21

# Non-standard residue substitutions (map to standard)
NON_STANDARD_AA_SUBSTITUTIONS = {
    'MSE': 'MET',  # Selenomethionine → Methionine
    'SEC': 'CYS',  # Selenocysteine → Cysteine
    'PYL': 'LYS',  # Pyrrolysine → Lysine
    'HYP': 'PRO',  # Hydroxyproline → Proline
    # Add more as needed
}

# Backbone atom names
BACKBONE_ATOM_NAMES = ['N', 'CA', 'C', 'O']

# Element Symbol Mappings

ELEMENT_SYMBOL_TO_ATOMIC_NUMBER = {
    'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9,
    'P': 15, 'S': 16, 'Cl': 17, 'Br': 35, 'I': 53,
}

ATOMIC_NUMBER_TO_ELEMENT_SYMBOL = {
    v: k for k, v in ELEMENT_SYMBOL_TO_ATOMIC_NUMBER.items()
}

# Utility Functions

def get_num_atom_types(mode: str = 'add_aromatic') -> int:
    """Get number of atom types for a given mode."""
    return NUM_ATOM_TYPES[mode]


def get_num_bond_types() -> int:
    """Get number of bond types."""
    return len(BOND_TYPES)


def get_num_aa_types() -> int:
    """Get number of amino acid types (including unknown)."""
    return NUM_AA_TYPES
