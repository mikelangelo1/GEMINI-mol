"""
Ligand data validator.

Validates small molecule ligand data for completeness and consistency.
"""

import numpy as np
from typing import Dict
from .base import BaseValidator, ValidationResult


class LigandValidator(BaseValidator):
    """
    Validator for ligand molecule data.

    Checks ligand dictionaries from parsers for:
    - Required fields presence
    - Non-empty arrays
    - Consistent array lengths
    - Valid atomic numbers and bond types
    - Valid coordinate ranges
    - Bond connectivity

    Example:
        >>> validator = LigandValidator()
        >>> result = validator.validate(ligand_dict)
        >>> if not result.is_valid:
        ...     print(result.errors)
    """

    def __init__(
        self,
        min_atoms: int = 1,
        max_atoms: int = 200,
        coordinate_range: float = 10000.0,
        check_connectivity: bool = True
    ):
        """
        Initialize ligand validator.

        Args:
            min_atoms: Minimum number of atoms required
            max_atoms: Maximum number of atoms allowed
            coordinate_range: Maximum absolute coordinate value (Angstroms)
            check_connectivity: Whether to validate molecular connectivity
        """
        self.min_atoms = min_atoms
        self.max_atoms = max_atoms
        self.coordinate_range = coordinate_range
        self.check_connectivity = check_connectivity

    def validate(self, data: Dict[str, np.ndarray]) -> ValidationResult:
        """
        Validate ligand data dictionary.

        Args:
            data: Ligand dictionary from parser

        Returns:
            ValidationResult indicating whether ligand data is valid
        """
        result = ValidationResult(is_valid=True)

        # Check required fields
        required_fields = ['pos', 'element', 'bond_index', 'bond_type']
        for field in required_fields:
            if not self._check_required_field(data, field, result):
                return result

        # Check that atom arrays are not empty
        if not self._check_array_not_empty(data, 'pos', result):
            return result
        if not self._check_array_not_empty(data, 'element', result):
            return result

        # Get number of atoms
        num_atoms = len(data['element'])
        result.metadata['num_atoms'] = num_atoms

        # Check atom count range
        if num_atoms < self.min_atoms:
            result.add_error(
                f"Too few atoms: {num_atoms} < {self.min_atoms}"
            )
        if num_atoms > self.max_atoms:
            result.add_error(
                f"Too many atoms: {num_atoms} > {self.max_atoms}"
            )

        # Check array lengths match
        if not self._check_arrays_same_length(data, 'pos', 'element', result):
            return result

        # Check position array shape
        if not self._check_array_shape(data, 'pos', (None, 3), result):
            return result

        # Check coordinate validity
        pos = data['pos']
        if np.any(np.isnan(pos)):
            result.add_error("Positions contain NaN values")
        if np.any(np.isinf(pos)):
            result.add_error("Positions contain infinite values")
        if np.any(np.abs(pos) > self.coordinate_range):
            result.add_warning(
                f"Some coordinates exceed range ±{self.coordinate_range} Angstroms"
            )

        # Check element validity
        element = data['element']
        if np.any(element < 1):
            result.add_error("Invalid atomic numbers: must be >= 1")
        if np.any(element > 118):
            result.add_error("Invalid atomic numbers: must be <= 118")

        # Check bond data
        bond_index = data['bond_index']
        bond_type = data['bond_type']

        # Check bond_index shape (should be [2, num_bonds])
        if bond_index.size > 0:
            if not self._check_array_shape(data, 'bond_index', (2, None), result, check_first_dim=True):
                return result

            num_bonds = bond_index.shape[1]
            result.metadata['num_bonds'] = num_bonds

            # Check bond indices are valid
            indices_in_range = True
            if np.any(bond_index < 0):
                result.add_error("Bond indices contain negative values")
                indices_in_range = False
            if np.any(bond_index >= num_atoms):
                result.add_error(
                    f"Bond indices out of range: max index {bond_index.max()} >= num_atoms {num_atoms}"
                )
                indices_in_range = False

            # Check bond types are valid (1-4)
            if np.any(bond_type < 1):
                result.add_error("Invalid bond types: must be >= 1")
            if np.any(bond_type > 4):
                result.add_error("Invalid bond types: must be <= 4 (single/double/triple/aromatic)")

            # Check bond_type length matches bond_index
            if len(bond_type) != num_bonds:
                result.add_error(
                    f"bond_type length ({len(bond_type)}) doesn't match "
                    f"number of bonds ({num_bonds})"
                )

            # Check for self-loops
            if np.any(bond_index[0] == bond_index[1]):
                result.add_error("Bond graph contains self-loops")

            # Connectivity check. Only meaningful once the indices are known to
            # address real atoms: building the adjacency list from an
            # out-of-range index raises IndexError, which would turn an
            # already-reported validation error into a crash.
            if self.check_connectivity and num_atoms > 1 and indices_in_range:
                if not self._check_molecular_connectivity(bond_index, num_atoms, result):
                    result.add_warning("Molecule appears to be disconnected")

        else:
            result.metadata['num_bonds'] = 0
            if num_atoms > 1:
                result.add_warning("Molecule has multiple atoms but no bonds")

        # Check SMILES if present
        if 'smiles' in data:
            smiles = data['smiles']
            if not smiles or len(smiles) == 0:
                result.add_warning("SMILES string is empty")

        # Check center of mass if present
        if 'center_of_mass' in data:
            com = data['center_of_mass']
            if com.shape != (3,):
                result.add_error(
                    f"center_of_mass should be shape (3,), got {com.shape}"
                )
            if np.any(np.isnan(com)) or np.any(np.isinf(com)):
                result.add_error("center_of_mass contains invalid values")

        # Quality checks
        unique_elements = len(np.unique(element))
        result.metadata['num_unique_elements'] = unique_elements

        return result

    def _check_molecular_connectivity(
        self,
        bond_index: np.ndarray,
        num_atoms: int,
        result: ValidationResult
    ) -> bool:
        """
        Check if molecule graph is connected.

        Uses BFS to check if all atoms are reachable from atom 0.

        Args:
            bond_index: Bond index array [2, num_bonds]
            num_atoms: Number of atoms
            result: ValidationResult (for metadata)

        Returns:
            True if molecule is connected, False otherwise
        """
        if num_atoms == 1:
            return True

        if bond_index.size == 0:
            return False

        # Build adjacency list
        adjacency = [set() for _ in range(num_atoms)]
        for i in range(bond_index.shape[1]):
            src, dst = bond_index[0, i], bond_index[1, i]
            adjacency[src].add(dst)

        # BFS from atom 0
        visited = set([0])
        queue = [0]

        while queue:
            current = queue.pop(0)
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        num_connected = len(visited)
        result.metadata['num_connected_atoms'] = num_connected

        return num_connected == num_atoms
