"""
Functional group detection and encoding.

Detects 25+ common functional groups in small molecules using SMARTS patterns.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# Functional Group Definitions (SMARTS patterns)

# 25 common functional groups found in drug-like molecules
FUNCTIONAL_GROUP_SMARTS = {
    # Aromatic rings
    'benzene': 'c1ccccc1',
    'naphthalene': 'c1ccc2ccccc2c1',

    # Nitrogen heterocycles (5-membered)
    'pyrazole': 'c1cn[nH]c1',
    'imidazole': 'c1c[nH]cn1',

    # Nitrogen heterocycles (6-membered)
    'pyridine': 'c1ccncc1',
    'pyrimidine': 'c1cncnc1',

    # Fused heterocycles
    'purine': 'c1ncc2nc[nH]c2n1',  # Adenine-like
    'quinoline': 'c1ccc2ncccc2c1',
    'benzimidazole': 'c1ccc2[nH]cnc2c1',
    'indole': 'c1ccc2[nH]ccc2c1',

    # Sulfur heterocycles
    'thiophene': 'c1ccsc1',
    'thiazole': 'c1cscn1',

    # Oxygen-containing groups
    'amide': 'NC=O',
    'carboxyl': 'O=CO',  # Carboxylic acid / ester
    'acetal': 'OCO',
    'uracil': 'O=c1cc[nH]c(=O)[nH]1',

    # Nitrogen-containing groups
    'sulfonamide': 'NS(=O)=O',
    'guanidine': 'N=CN',
    'urea': 'NC(N)=O',
    'hydroxamic_acid': 'O=CNO',
    'carbamate': 'NC(=O)O',
    'nitro': 'O=[N+][O-]',

    # Phosphorus-containing groups
    'phosphate': 'O=P(O)(O)O',
    'phosphonate': 'O=P(O)O',

    # Other groups
    'sulfone': 'O=S=O',
}

# Single atom types (for atoms not in functional groups)
SINGLE_ATOM_TYPES = ['C', 'N', 'O', 'F', 'Cl', 'Br', 'S', 'I', 'P', 'B']

# Functional Group Indexing

# Create ordered list of all functional groups
FG_LIST = list(FUNCTIONAL_GROUP_SMARTS.keys())

# Add "Others" category for unknown/unmatched atoms
FG_LIST.append('Others')

# Create bidirectional mappings
FG_NAME_TO_INDEX = {name: idx for idx, name in enumerate(FG_LIST)}
FG_INDEX_TO_NAME = {idx: name for name, idx in FG_NAME_TO_INDEX.items()}

# Number of functional group types
NUM_FG_TYPES = len(FG_LIST)  # 26 (25 groups + Others)

# Special indices
OTHERS_INDEX = FG_NAME_TO_INDEX['Others']

# Priority Order for Overlapping Groups

# When a molecule has overlapping functional group matches,
# assign atoms to the most specific group (higher priority = matched first)
FG_PRIORITY = {
    # Fused heterocycles (most specific) - highest priority
    'purine': 10,
    'quinoline': 10,
    'benzimidazole': 10,
    'indole': 10,
    'naphthalene': 10,

    # Nitrogen/sulfur heterocycles - medium-high priority
    'pyrazole': 8,
    'imidazole': 8,
    'thiazole': 8,
    'pyrimidine': 8,

    # Simple aromatic rings - medium priority
    'pyridine': 6,
    'thiophene': 6,
    'benzene': 5,  # Most common, lower priority

    # Functional groups - medium priority
    'sulfonamide': 7,
    'phosphate': 7,
    'phosphonate': 7,
    'uracil': 7,
    'hydroxamic_acid': 7,
    'carbamate': 7,

    # Common groups - lower priority
    'amide': 4,
    'carboxyl': 4,
    'urea': 4,
    'guanidine': 4,
    'nitro': 4,
    'sulfone': 4,
    'acetal': 3,

    # Default
    'Others': 0,
}

# Functional Group Detector Class

class FunctionalGroupDetector:
    """
    Detect functional groups in molecules using SMARTS patterns.

    Assigns each atom to the most specific functional group it belongs to.
    Atoms not matching any pattern are assigned to "Others".

    Example:
        >>> detector = FunctionalGroupDetector()
        >>> mol = Chem.MolFromSmiles('CCc1ccccc1NC(=O)c2ccccc2')
        >>> fg_types = detector.detect_groups(mol)
        >>> fg_types
        array([25, 25, 0, 0, 0, 0, 0, 0, 6, 6, 6, 6, 0, 0, 0, 0, 0, 0])
        #      Others  benzene... amide... benzene...
    """

    def __init__(self):
        """Initialize detector with compiled SMARTS patterns."""
        try:
            from rdkit import Chem
        except ImportError:
            raise ImportError(
                "RDKit is required for functional group detection. "
                "Install with: conda install -c conda-forge rdkit"
            )

        # Compile all SMARTS patterns
        self.patterns = {}
        self.priorities = {}

        for fg_name, smarts in FUNCTIONAL_GROUP_SMARTS.items():
            try:
                pattern = Chem.MolFromSmarts(smarts)
                if pattern is not None:
                    self.patterns[fg_name] = pattern
                    self.priorities[fg_name] = FG_PRIORITY.get(fg_name, 5)
                else:
                    logger.warning(f"Could not compile SMARTS for {fg_name}: {smarts}")
            except Exception as e:
                logger.warning(f"Error compiling SMARTS for {fg_name}: {e}")

        logger.info(f"FunctionalGroupDetector initialized with {len(self.patterns)} patterns")

    def detect_groups(
        self,
        mol,
        return_matches: bool = False
    ) -> np.ndarray:
        """
        Detect functional groups and assign each atom to a group.

        Args:
            mol: RDKit molecule object
            return_matches: If True, also return list of matches per group

        Returns:
            fg_types: Array of functional group indices [num_atoms]
            (matches: Optional dict of {fg_name: [match_tuples]} if return_matches=True)

        Example:
            >>> fg_types = detector.detect_groups(mol)
            >>> fg_types[5]  # Functional group index for atom 5
            0  # benzene
        """
        from rdkit import Chem

        if mol is None:
            raise ValueError("Invalid molecule object")

        num_atoms = mol.GetNumAtoms()

        # Initialize all atoms to "Others"
        fg_types = np.full(num_atoms, OTHERS_INDEX, dtype=np.int64)

        # Store all matches with priorities
        atom_assignments = {}  # {atom_idx: (fg_name, priority)}
        all_matches = {} if return_matches else None

        # Match each functional group pattern
        for fg_name, pattern in self.patterns.items():
            try:
                matches = mol.GetSubstructMatches(pattern)

                if return_matches:
                    all_matches[fg_name] = matches

                if matches:
                    priority = self.priorities[fg_name]
                    fg_idx = FG_NAME_TO_INDEX[fg_name]

                    # For each match, try to assign atoms
                    for match in matches:
                        for atom_idx in match:
                            # Assign to this group if:
                            # 1. Atom not yet assigned (still "Others"), OR
                            # 2. This group has higher priority than current assignment
                            current_assignment = atom_assignments.get(atom_idx)

                            if current_assignment is None:
                                # First assignment
                                atom_assignments[atom_idx] = (fg_name, priority)
                                fg_types[atom_idx] = fg_idx

                            elif priority > current_assignment[1]:
                                # Higher priority group - reassign
                                atom_assignments[atom_idx] = (fg_name, priority)
                                fg_types[atom_idx] = fg_idx

            except Exception as e:
                logger.debug(f"Error matching pattern {fg_name}: {e}")
                continue

        logger.debug(
            f"Detected functional groups: "
            f"{len([a for a in fg_types if a != OTHERS_INDEX])}/{num_atoms} atoms assigned"
        )

        if return_matches:
            return fg_types, all_matches
        return fg_types

    def get_fg_counts(self, mol) -> Dict[str, int]:
        """
        Count occurrences of each functional group in molecule.

        Args:
            mol: RDKit molecule

        Returns:
            Dictionary of {fg_name: count}

        Example:
            >>> counts = detector.get_fg_counts(mol)
            >>> counts['benzene']
            2  # Molecule has 2 benzene rings
        """
        fg_types = self.detect_groups(mol)
        counts = {}

        for fg_name, fg_idx in FG_NAME_TO_INDEX.items():
            count = np.sum(fg_types == fg_idx)
            if count > 0:
                counts[fg_name] = int(count)

        return counts

    def get_fg_summary(self, mol) -> str:
        """
        Get human-readable summary of functional groups in molecule.

        Args:
            mol: RDKit molecule

        Returns:
            String summary

        Example:
            >>> summary = detector.get_fg_summary(mol)
            >>> print(summary)
            Functional Groups:
              - benzene: 12 atoms (2 occurrences)
              - amide: 3 atoms (1 occurrence)
              - Others: 3 atoms
        """
        from rdkit import Chem

        fg_types = self.detect_groups(mol)
        counts = self.get_fg_counts(mol)

        lines = [f"Molecule: {Chem.MolToSmiles(mol)}"]
        lines.append(f"Total atoms: {mol.GetNumAtoms()}")
        lines.append("Functional Groups:")

        # Sort by count (most common first)
        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)

        for fg_name, atom_count in sorted_counts:
            if fg_name == 'Others':
                lines.append(f"  - {fg_name}: {atom_count} atoms")
            else:
                # Estimate number of occurrences (rough approximation)
                pattern = self.patterns.get(fg_name)
                if pattern:
                    matches = mol.GetSubstructMatches(pattern)
                    num_occurrences = len(matches)
                    lines.append(
                        f"  - {fg_name}: {atom_count} atoms "
                        f"({num_occurrences} occurrence{'s' if num_occurrences > 1 else ''})"
                    )
                else:
                    lines.append(f"  - {fg_name}: {atom_count} atoms")

        return '\n'.join(lines)

# Utility Functions

def get_num_fg_types() -> int:
    """Get total number of functional group types (including Others)."""
    return NUM_FG_TYPES

def get_fg_name(fg_index: int) -> str:
    """Get functional group name from index."""
    return FG_INDEX_TO_NAME.get(fg_index, 'Others')

def get_fg_index(fg_name: str) -> int:
    """Get functional group index from name."""
    return FG_NAME_TO_INDEX.get(fg_name, OTHERS_INDEX)

# Quick Test Function

def test_detector():
    """Quick test of functional group detector."""
    try:
        from rdkit import Chem
    except ImportError:
        print("RDKit not available, skipping test")
        return

    detector = FunctionalGroupDetector()

    # Test molecules
    test_cases = [
        ('c1ccccc1', 'benzene'),
        ('CCc1ccccc1', 'ethylbenzene'),
        ('CC(=O)Nc1ccccc1', 'acetanilide (amide + benzene)'),
        ('c1ccc2[nH]ccc2c1', 'indole'),
        ('c1ccncc1', 'pyridine'),
        ('O=C(O)Cc1ccccc1', 'phenylacetic acid'),
    ]

    print("Testing Functional Group Detector")
    print("=" * 60)

    for smiles, description in test_cases:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"\nFailed to parse: {smiles}")
            continue

        print(f"\n{description}")
        print(f"SMILES: {smiles}")
        print(detector.get_fg_summary(mol))
        print("-" * 60)

if __name__ == '__main__':
    test_detector()
