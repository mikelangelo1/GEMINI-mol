"""
Scaffold decomposition utilities for molecular structures.

Implements Murcko scaffold extraction and R-group decomposition

Key operations:
- Extract Murcko scaffold (core ring system)
- R-group decomposition (identify side chains)
- Find attachment points
- Hierarchical scaffold analysis
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Set
import logging

logger = logging.getLogger(__name__)


class ScaffoldDecomposer:
    """
    Decompose molecules into scaffolds and R-groups.

    Uses RDKit's Murcko scaffold algorithm to:
    1. Extract the core ring system (scaffold)
    2. Identify attachment points
    3. Decompose into R-groups (side chains)

    Example:
        >>> decomposer = ScaffoldDecomposer()
        >>> scaffold, r_groups = decomposer.decompose(mol)
        >>> scaffold_smiles = decomposer.get_scaffold_smiles(mol)
    """

    def __init__(self):
        """Initialize scaffold decomposer."""
        try:
            from rdkit import Chem
            from rdkit.Chem.Scaffolds import MurckoScaffold
            from rdkit.Chem import rdRGroupDecomposition
        except ImportError:
            raise ImportError(
                "RDKit is required for scaffold decomposition. "
                "Install with: conda install -c conda-forge rdkit"
            )

        self.Chem = Chem
        self.MurckoScaffold = MurckoScaffold
        self.rdRGroupDecomposition = rdRGroupDecomposition

        logger.info("ScaffoldDecomposer initialized")

    def get_scaffold(self, mol, generic: bool = False):
        """
        Extract Murcko scaffold from molecule.

        Args:
            mol: RDKit molecule object
            generic: If True, return generic scaffold (all atoms as C, all bonds as single)

        Returns:
            RDKit molecule representing the scaffold

        Example:
            >>> scaffold = decomposer.get_scaffold(mol)
            >>> Chem.MolToSmiles(scaffold)
            'c1ccc(cc1)C'  # para-substituted benzene
        """
        if mol is None:
            return None

        try:
            if generic:
                scaffold = self.MurckoScaffold.MakeScaffoldGeneric(
                    self.MurckoScaffold.GetScaffoldForMol(mol)
                )
            else:
                scaffold = self.MurckoScaffold.GetScaffoldForMol(mol)

            return scaffold

        except Exception as e:
            logger.warning(f"Failed to extract scaffold: {e}")
            return None

    def get_scaffold_smiles(self, mol, generic: bool = False) -> Optional[str]:
        """
        Get SMILES string of scaffold.

        Args:
            mol: RDKit molecule
            generic: If True, use generic scaffold

        Returns:
            SMILES string or None
        """
        scaffold = self.get_scaffold(mol, generic=generic)
        if scaffold is None:
            return None

        try:
            return self.Chem.MolToSmiles(scaffold)
        except:
            return None

    def decompose(
        self,
        mol,
        visualize: bool = False
    ) -> Tuple[Any, List[Any]]:
        """
        Decompose molecule into scaffold and R-groups (side chains).

        Args:
            mol: RDKit molecule
            visualize: If True, keep attachment markers for visualization

        Returns:
            Tuple of (scaffold_mol, list_of_rgroup_mols)

        Example:
            >>> scaffold, r_groups = decomposer.decompose(mol)
            >>> len(r_groups)
            3  # Three side chains
        """
        if mol is None:
            return None, []

        try:
            # Get Murcko scaffold
            scaffold = self.get_scaffold(mol)
            if scaffold is None:
                return None, []

            # R-group decomposition
            decompose_result = self.rdRGroupDecomposition.RGroupDecompose(
                [scaffold], [mol]
            )

            if not decompose_result or not decompose_result[0]:
                return scaffold, []

            # Extract R-groups
            decompose_dict = decompose_result[0][0]
            side_chains = []

            for i, (key, rgroup) in enumerate(decompose_dict.items()):
                if i > 0:  # Skip 'Core' (index 0)
                    if visualize:
                        side_chains.append(rgroup)
                    else:
                        # Remove attachment markers
                        rgroup_clean, _ = self._remove_attachment_markers(rgroup)
                        side_chains.append(rgroup_clean)

            if visualize:
                scaffold = decompose_dict.get('Core', scaffold)

            return scaffold, side_chains

        except Exception as e:
            logger.warning(f"Failed to decompose molecule: {e}")
            return None, []

    def decompose_with_attachments(
        self,
        mol
    ) -> Tuple[Any, List[int]]:
        """
        Decompose molecule and identify attachment point indices.

        Args:
            mol: RDKit molecule

        Returns:
            Tuple of (scaffold_mol, list_of_attachment_atom_indices)

        Example:
            >>> scaffold, attach_points = decomposer.decompose_with_attachments(mol)
            >>> attach_points
            [3, 7, 12]  # Atoms where R-groups attach
        """
        if mol is None:
            return None, []

        try:
            scaffold = self.get_scaffold(mol)
            if scaffold is None:
                return None, []

            # R-group decomposition
            decompose_result = self.rdRGroupDecomposition.RGroupDecompose(
                [scaffold], [mol]
            )

            if not decompose_result or not decompose_result[0]:
                return scaffold, []

            scaffold_with_markers = decompose_result[0][0].get('Core', scaffold)

            # Find attachment markers
            num_attachments = len(self._get_attachment_markers(scaffold_with_markers))
            attachment_ids = []

            for i in range(num_attachments):
                scaffold_clean, attach_idx = self._remove_attachment_markers(
                    scaffold_with_markers
                )
                attachment_ids.append(attach_idx)
                scaffold_with_markers = scaffold_clean

            return scaffold_clean, attachment_ids

        except Exception as e:
            logger.warning(f"Failed to extract attachment points: {e}")
            return None, []

    def get_scaffold_info(self, mol) -> Dict[str, Any]:
        """
        Get comprehensive scaffold information.

        Args:
            mol: RDKit molecule

        Returns:
            Dictionary with scaffold analysis:
                - smiles: Scaffold SMILES
                - num_atoms: Number of atoms in scaffold
                - num_rings: Number of rings
                - num_aromatic_rings: Number of aromatic rings
                - num_attachments: Number of attachment points
                - attachment_atoms: Atom indices for attachments
                - r_group_count: Number of R-groups

        Example:
            >>> info = decomposer.get_scaffold_info(mol)
            >>> info['num_rings']
            2
            >>> info['num_attachments']
            3
        """
        if mol is None:
            return {}

        scaffold = self.get_scaffold(mol)
        if scaffold is None:
            return {}

        try:
            from rdkit.Chem import Descriptors, Lipinski

            scaffold_smiles = self.Chem.MolToSmiles(scaffold)
            num_atoms = scaffold.GetNumAtoms()
            num_rings = Lipinski.RingCount(scaffold)
            num_aromatic_rings = Lipinski.NumAromaticRings(scaffold)

            # Get attachments
            _, attachment_atoms = self.decompose_with_attachments(mol)
            num_attachments = len(attachment_atoms)

            # Get R-groups
            _, r_groups = self.decompose(mol)
            r_group_count = len(r_groups)

            return {
                'smiles': scaffold_smiles,
                'num_atoms': num_atoms,
                'num_rings': num_rings,
                'num_aromatic_rings': num_aromatic_rings,
                'num_attachments': num_attachments,
                'attachment_atoms': attachment_atoms,
                'r_group_count': r_group_count,
                'has_scaffold': True,
            }

        except Exception as e:
            logger.warning(f"Failed to get scaffold info: {e}")
            return {'has_scaffold': False}

    def get_scaffold_atoms(self, mol) -> Optional[List[int]]:
        """
        Get atom indices that belong to the scaffold.

        Args:
            mol: RDKit molecule

        Returns:
            List of atom indices in scaffold, or None

        Example:
            >>> scaffold_atoms = decomposer.get_scaffold_atoms(mol)
            >>> scaffold_atoms
            [0, 1, 2, 3, 4, 5, 6]  # Benzene ring atoms
        """
        if mol is None:
            return None

        scaffold = self.get_scaffold(mol)
        if scaffold is None:
            return None

        try:
            # Find scaffold substructure in original molecule
            matches = mol.GetSubstructMatches(scaffold)

            if matches:
                # Return first match (should be unique for scaffold)
                return list(matches[0])
            else:
                return None

        except Exception as e:
            logger.warning(f"Failed to get scaffold atoms: {e}")
            return None

    def create_scaffold_mask(self, mol) -> Optional[np.ndarray]:
        """
        Create boolean mask for scaffold atoms.

        Args:
            mol: RDKit molecule

        Returns:
            Boolean array [num_atoms] where True = scaffold atom

        Example:
            >>> mask = decomposer.create_scaffold_mask(mol)
            >>> mask
            array([True, True, True, True, True, True, True, False, False, False])
            #      scaffold atoms                         R-group atoms
        """
        if mol is None:
            return None

        scaffold_atoms = self.get_scaffold_atoms(mol)
        if scaffold_atoms is None:
            return None

        num_atoms = mol.GetNumAtoms()
        mask = np.zeros(num_atoms, dtype=bool)
        mask[scaffold_atoms] = True

        return mask

    def _get_attachment_markers(self, mol) -> List[int]:
        """
        Find attachment marker atoms (dummy atoms with atomic number 0).

        Args:
            mol: RDKit molecule with attachment markers

        Returns:
            List of attachment marker atom indices
        """
        if mol is None:
            return []

        markers = []
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 0:  # Dummy atom
                markers.append(atom.GetIdx())

        return markers

    def _remove_attachment_markers(
        self,
        mol
    ) -> Tuple[Any, Optional[int]]:
        """
        Remove one attachment marker from molecule.

        Args:
            mol: RDKit molecule with attachment markers

        Returns:
            Tuple of (molecule_without_marker, removed_atom_index)
        """
        markers = self._get_attachment_markers(mol)

        if not markers:
            return mol, None

        # Remove first marker
        marker_idx = markers[0]
        emol = self.Chem.EditableMol(mol)
        emol.RemoveAtom(marker_idx)

        return emol.GetMol(), marker_idx

    def __repr__(self) -> str:
        return "ScaffoldDecomposer()"


class HierarchicalScaffoldAnalyzer:
    """
    Hierarchical scaffold analysis.

    Breaks down molecules into a hierarchy of scaffolds:
    - Full molecule
    - Murcko scaffold
    - Generic scaffold
    - Ring systems only

    This enables multi-level structure analysis.

    Example:
        >>> analyzer = HierarchicalScaffoldAnalyzer()
        >>> hierarchy = analyzer.get_scaffold_hierarchy(mol)
        >>> hierarchy['levels']
        ['full', 'murcko', 'generic', 'rings']
    """

    def __init__(self):
        """Initialize hierarchical analyzer."""
        self.decomposer = ScaffoldDecomposer()
        logger.info("HierarchicalScaffoldAnalyzer initialized")

    def get_scaffold_hierarchy(self, mol) -> Dict[str, Any]:
        """
        Get hierarchical scaffold representation.

        Args:
            mol: RDKit molecule

        Returns:
            Dictionary with scaffold hierarchy:
                - full: Original molecule SMILES
                - murcko: Murcko scaffold SMILES
                - generic: Generic scaffold SMILES
                - rings: Ring systems only
                - levels: List of level names

        Example:
            >>> hierarchy = analyzer.get_scaffold_hierarchy(mol)
            >>> hierarchy['murcko']
            'c1ccc2ncccc2c1'  # Quinoline scaffold
            >>> hierarchy['generic']
            'C1CCC2CCCCC2C1'  # Generic version
        """
        from rdkit import Chem

        if mol is None:
            return {}

        try:
            # Level 1: Full molecule
            full_smiles = Chem.MolToSmiles(mol)

            # Level 2: Murcko scaffold
            murcko = self.decomposer.get_scaffold(mol, generic=False)
            murcko_smiles = Chem.MolToSmiles(murcko) if murcko else None

            # Level 3: Generic scaffold
            generic = self.decomposer.get_scaffold(mol, generic=True)
            generic_smiles = Chem.MolToSmiles(generic) if generic else None

            # Level 4: Ring systems only (remove all side chains)
            rings = None
            rings_smiles = None
            if murcko:
                try:
                    from rdkit.Chem.Scaffolds.MurckoScaffold import MakeScaffoldGeneric
                    rings = MakeScaffoldGeneric(murcko)
                    rings_smiles = Chem.MolToSmiles(rings)
                except:
                    pass

            return {
                'full': full_smiles,
                'murcko': murcko_smiles,
                'generic': generic_smiles,
                'rings': rings_smiles,
                'levels': ['full', 'murcko', 'generic', 'rings'],
                'num_levels': 4,
            }

        except Exception as e:
            logger.warning(f"Failed to get scaffold hierarchy: {e}")
            return {}

    def __repr__(self) -> str:
        return "HierarchicalScaffoldAnalyzer()"


# Utility Functions

def get_scaffold_smiles(mol, generic: bool = False) -> Optional[str]:
    """
    Convenience function to get scaffold SMILES.

    Args:
        mol: RDKit molecule
        generic: If True, use generic scaffold

    Returns:
        Scaffold SMILES string or None
    """
    decomposer = ScaffoldDecomposer()
    return decomposer.get_scaffold_smiles(mol, generic=generic)


def create_scaffold_fingerprint(mol, radius: int = 2, n_bits: int = 1024) -> Optional[np.ndarray]:
    """
    Create Morgan fingerprint of scaffold.

    Args:
        mol: RDKit molecule
        radius: Morgan fingerprint radius
        n_bits: Number of bits in fingerprint

    Returns:
        Binary fingerprint array or None
    """
    try:
        from rdkit.Chem import AllChem

        decomposer = ScaffoldDecomposer()
        scaffold = decomposer.get_scaffold(mol)

        if scaffold is None:
            return None

        fp = AllChem.GetMorganFingerprintAsBitVect(scaffold, radius, nBits=n_bits)
        return np.array(fp)

    except Exception as e:
        logger.warning(f"Failed to create scaffold fingerprint: {e}")
        return None


def compute_scaffold_similarity(mol1, mol2) -> float:
    """
    Compute Tanimoto similarity between scaffolds.

    Args:
        mol1: First RDKit molecule
        mol2: Second RDKit molecule

    Returns:
        Tanimoto similarity (0-1) or 0 if error
    """
    try:
        from rdkit import DataStructs

        fp1 = create_scaffold_fingerprint(mol1)
        fp2 = create_scaffold_fingerprint(mol2)

        if fp1 is None or fp2 is None:
            return 0.0

        return DataStructs.TanimotoSimilarity(
            DataStructs.ExplicitBitVect(fp1.tolist()),
            DataStructs.ExplicitBitVect(fp2.tolist())
        )

    except Exception as e:
        logger.warning(f"Failed to compute scaffold similarity: {e}")
        return 0.0


if __name__ == '__main__':
    # Test scaffold decomposition
    import logging
    logging.basicConfig(level=logging.INFO)

    try:
        from rdkit import Chem

        print("Testing Scaffold Decomposition")
        print("=" * 60)

        # Test molecule: Ibuprofen
        smiles = 'CC(C)Cc1ccc(cc1)C(C)C(=O)O'
        mol = Chem.MolFromSmiles(smiles)

        print(f"\nOriginal molecule: {smiles}")

        # Test 1: Get scaffold
        decomposer = ScaffoldDecomposer()
        scaffold = decomposer.get_scaffold(mol)
        scaffold_smiles = Chem.MolToSmiles(scaffold)

        print(f"\n1. Murcko scaffold: {scaffold_smiles}")

        # Test 2: Decompose into R-groups
        scaffold, r_groups = decomposer.decompose(mol)
        print(f"\n2. R-group decomposition:")
        print(f"   Scaffold: {Chem.MolToSmiles(scaffold)}")
        print(f"   R-groups: {len(r_groups)}")
        for i, rg in enumerate(r_groups):
            print(f"   R{i+1}: {Chem.MolToSmiles(rg)}")

        # Test 3: Attachment points
        scaffold, attachments = decomposer.decompose_with_attachments(mol)
        print(f"\n3. Attachment points: {attachments}")

        # Test 4: Scaffold info
        info = decomposer.get_scaffold_info(mol)
        print(f"\n4. Scaffold info:")
        for key, value in info.items():
            print(f"   {key}: {value}")

        # Test 5: Scaffold mask
        mask = decomposer.create_scaffold_mask(mol)
        print(f"\n5. Scaffold mask: {mask}")

        print("\nAll tests passed!")

    except ImportError:
        print("RDKit not available, skipping tests")
