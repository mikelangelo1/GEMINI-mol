"""
Ligand molecule parser for SDF files.

Provides clean parsing of small molecules into structured dictionaries
suitable for molecular generation tasks.
"""

import os
import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

# Bond type encoding
BOND_TYPES = {
    'SINGLE': 1,
    'DOUBLE': 2,
    'TRIPLE': 3,
    'AROMATIC': 4
}


def parse_sdf_file(path: str) -> Dict[str, np.ndarray]:
    """
    Parse SDF file and extract ligand molecular information.

    Extracts atom positions, elements, bonds, SMILES, and molecular features
    from SDF format files using RDKit.

    Args:
        path: Path to SDF file (or MOL2 file)

    Returns:
        Dictionary with keys:
            - smiles: str, canonical SMILES
            - element: (N,) atomic numbers
            - pos: (N, 3) 3D coordinates
            - bond_index: (2, M) bond indices (bidirectional)
            - bond_type: (M,) bond types (1=single, 2=double, 3=triple, 4=aromatic)
            - center_of_mass: (3,) molecular center of mass
            - atom_feature: (N, num_features) atom family features (optional)
            - hybridization: (N,) hybridization strings (optional)

    Raises:
        ImportError: If RDKit is not available
        ValueError: If file cannot be parsed or is invalid

    Example:
        >>> ligand_dict = parse_sdf_file("ligand.sdf")
        >>> print(ligand_dict['pos'].shape)  # (num_atoms, 3)
        >>> print(ligand_dict['bond_index'].shape)  # (2, num_bonds)
    """
    try:
        from rdkit import Chem
        from rdkit import RDConfig
        from rdkit.Chem import ChemicalFeatures
    except ImportError:
        raise ImportError(
            "RDKit is required for SDF parsing. "
            "Install with: conda install -c conda-forge rdkit"
        )

    # Read molecule from file
    try:
        if path.endswith('.sdf'):
            rdmol = Chem.MolFromMolFile(path, sanitize=False)
        elif path.endswith('.mol2'):
            rdmol = Chem.MolFromMol2File(path, sanitize=False)
        else:
            raise ValueError(f"Unsupported file format. Expected .sdf or .mol2, got {path}")

        if rdmol is None:
            raise ValueError(f"Could not read molecule from {path}")

        Chem.SanitizeMol(rdmol)
        rdmol = Chem.RemoveHs(rdmol)

    except Exception as e:
        raise ValueError(f"Failed to parse SDF file {path}: {e}")

    rd_num_atoms = rdmol.GetNumAtoms()

    if rd_num_atoms == 0:
        raise ValueError(f"No atoms found in SDF file {path}")

    # Get periodic table for atomic weights
    ptable = Chem.GetPeriodicTable()

    # Extract atom features (optional - chemical families)
    atom_feature = None
    try:
        fdefName = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
        if os.path.exists(fdefName):
            factory = ChemicalFeatures.BuildFeatureFactory(fdefName)
            # Atom families: Donor, Acceptor, Aromatic, etc.
            atom_families = ['Donor', 'Acceptor', 'Aromatic', 'Hydrophobe',
                            'LumpedHydrophobe', 'NegIonizable', 'PosIonizable']
            atom_families_id = {name: i for i, name in enumerate(atom_families)}

            feat_mat = np.zeros([rd_num_atoms, len(atom_families)], dtype=np.int64)
            for feat in factory.GetFeaturesForMol(rdmol):
                family = feat.GetFamily()
                if family in atom_families_id:
                    feat_mat[feat.GetAtomIds(), atom_families_id[family]] = 1
            atom_feature = feat_mat
    except Exception as e:
        logger.debug(f"Could not extract atom features: {e}")
        # atom_feature remains None

    # Get hybridization and aromaticity information
    hybridization = []
    is_aromatic = []
    for atom in rdmol.GetAtoms():
        hybr = str(atom.GetHybridization())
        aromatic = atom.GetIsAromatic()
        idx = atom.GetIdx()
        hybridization.append((idx, hybr))
        is_aromatic.append((idx, aromatic))

    # Sort by atom index to ensure consistent ordering
    hybridization = sorted(hybridization, key=lambda x: x[0])
    is_aromatic = sorted(is_aromatic, key=lambda x: x[0])

    # Extract just the values
    hybridization = [v[1] for v in hybridization]
    is_aromatic = [v[1] for v in is_aromatic]

    # Extract 3D positions
    if rdmol.GetNumConformers() == 0:
        raise ValueError(f"No 3D conformer found in {path}")

    pos = np.array(rdmol.GetConformers()[0].GetPositions(), dtype=np.float32)

    # Extract elements and compute center of mass
    element = []
    accum_pos = np.zeros(3, dtype=np.float32)
    accum_mass = 0.0

    for atom_idx in range(rd_num_atoms):
        atom = rdmol.GetAtomWithIdx(atom_idx)
        atom_num = atom.GetAtomicNum()
        element.append(atom_num)

        atom_weight = ptable.GetAtomicWeight(atom_num)
        accum_pos += pos[atom_idx] * atom_weight
        accum_mass += atom_weight

    center_of_mass = accum_pos / accum_mass
    element = np.array(element, dtype=np.int64)

    # Extract bonds
    # Bond types: 1=single, 2=double, 3=triple, 4=aromatic
    row, col, edge_type = [], [], []

    for bond in rdmol.GetBonds():
        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()

        # Add bidirectional edges
        row += [start, end]
        col += [end, start]

        # Map RDKit bond type to integer
        bond_type_str = str(bond.GetBondType())
        bond_type_int = BOND_TYPES.get(bond_type_str, 1)  # Default to single
        edge_type += [bond_type_int, bond_type_int]

    # Create edge index and type arrays
    if len(row) > 0:
        edge_index = np.array([row, col], dtype=np.int64)
        edge_type = np.array(edge_type, dtype=np.int64)

        # Sort edges for consistency
        perm = (edge_index[0] * rd_num_atoms + edge_index[1]).argsort()
        edge_index = edge_index[:, perm]
        edge_type = edge_type[perm]
    else:
        # Molecule with no bonds (single atom)
        edge_index = np.array([[], []], dtype=np.int64)
        edge_type = np.array([], dtype=np.int64)

    # Build result dictionary
    data = {
        'smiles': Chem.MolToSmiles(rdmol),
        'element': element,
        'pos': pos,
        'bond_index': edge_index,
        'bond_type': edge_type,
        'center_of_mass': center_of_mass,
        # Array of hybridization strings (consistent with other array features)
        'hybridization': np.array(hybridization, dtype=object),
        'is_aromatic': np.array(is_aromatic, dtype=np.bool_),  # Array of aromatic flags
    }

    # Add optional atom features (chemical families) if available
    if atom_feature is not None:
        data['atom_feature'] = atom_feature

    logger.debug(f"Parsed ligand with {rd_num_atoms} atoms and {len(edge_type)//2} bonds")

    return data


def get_num_atoms(ligand_dict: Dict) -> int:
    """Get number of atoms in ligand dictionary."""
    return len(ligand_dict['element'])


def get_num_bonds(ligand_dict: Dict) -> int:
    """Get number of bonds in ligand dictionary (undirected count)."""
    return ligand_dict['bond_index'].shape[1] // 2


def get_molecular_formula(ligand_dict: Dict) -> str:
    """
    Get molecular formula from ligand dictionary.

    Args:
        ligand_dict: Ligand dictionary from parse_sdf_file

    Returns:
        Molecular formula string (e.g., "C6H12O6")
    """
    try:
        from rdkit import Chem
    except ImportError:
        # Fallback: simple element counting
        from collections import Counter
        element_map = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 15: 'P', 16: 'S', 17: 'Cl'}
        counts = Counter(ligand_dict['element'])
        formula = ""
        for atomic_num in sorted(counts.keys()):
            symbol = element_map.get(atomic_num, f"#{atomic_num}")
            count = counts[atomic_num]
            formula += f"{symbol}{count if count > 1 else ''}"
        return formula

    # Use RDKit for proper molecular formula
    ptable = Chem.GetPeriodicTable()
    from collections import Counter
    counts = Counter(ligand_dict['element'])

    formula = ""
    # Standard order: C, H, then alphabetical
    if 6 in counts:  # Carbon
        formula += f"C{counts[6] if counts[6] > 1 else ''}"
        del counts[6]
    if 1 in counts:  # Hydrogen
        formula += f"H{counts[1] if counts[1] > 1 else ''}"
        del counts[1]

    for atomic_num in sorted(counts.keys()):
        symbol = ptable.GetElementSymbol(atomic_num)
        count = counts[atomic_num]
        formula += f"{symbol}{count if count > 1 else ''}"

    return formula if formula else "Unknown"
