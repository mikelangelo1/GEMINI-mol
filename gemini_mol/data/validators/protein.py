"""
Protein data validator.

Validates protein structure data for completeness and consistency.
"""

import numpy as np
from typing import Dict
from .base import BaseValidator, ValidationResult


class ProteinValidator(BaseValidator):
    """
    Validator for protein structure data.

    Checks protein dictionaries from parsers for:
    - Required fields presence
    - Non-empty arrays
    - Consistent array lengths
    - Valid atomic numbers
    - Valid coordinate ranges

    Example:
        >>> validator = ProteinValidator()
        >>> result = validator.validate(protein_dict)
        >>> if not result.is_valid:
        ...     print(result.errors)
    """

    def __init__(
        self,
        min_atoms: int = 1,
        max_atoms: int = 100000,
        coordinate_range: float = 10000.0
    ):
        """
        Initialize protein validator.

        Args:
            min_atoms: Minimum number of atoms required
            max_atoms: Maximum number of atoms allowed
            coordinate_range: Maximum absolute coordinate value (Angstroms)
        """
        self.min_atoms = min_atoms
        self.max_atoms = max_atoms
        self.coordinate_range = coordinate_range

    def validate(self, data: Dict[str, np.ndarray]) -> ValidationResult:
        """
        Validate protein data dictionary.

        Args:
            data: Protein dictionary from parser (should contain 'pos', 'element', etc.)

        Returns:
            ValidationResult indicating whether protein data is valid
        """
        result = ValidationResult(is_valid=True)

        # Check required fields
        required_fields = ['pos', 'element']
        for field in required_fields:
            if not self._check_required_field(data, field, result):
                return result  # Early exit if missing required field

        # Check that arrays are not empty
        for field in required_fields:
            if not self._check_array_not_empty(data, field, result):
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

        # Check optional fields if present
        if 'is_backbone' in data:
            if not self._check_arrays_same_length(data, 'pos', 'is_backbone', result):
                return result

        if 'atom_to_aa_type' in data:
            if not self._check_arrays_same_length(data, 'pos', 'atom_to_aa_type', result):
                return result

            # Check amino acid type range (0-20, with 20 being UNK)
            aa_types = data['atom_to_aa_type']
            if np.any(aa_types < 0):
                result.add_error("Invalid amino acid types: must be >= 0")
            if np.any(aa_types > 20):
                result.add_error("Invalid amino acid types: must be <= 20")

        # Check atom names if present
        if 'atom_name' in data:
            atom_names = data['atom_name']
            if isinstance(atom_names, np.ndarray):
                if len(atom_names) != num_atoms:
                    result.add_error(
                        f"atom_name length ({len(atom_names)}) doesn't match "
                        f"number of atoms ({num_atoms})"
                    )
            elif isinstance(atom_names, list):
                if len(atom_names) != num_atoms:
                    result.add_error(
                        f"atom_name length ({len(atom_names)}) doesn't match "
                        f"number of atoms ({num_atoms})"
                    )

        # Quality checks
        unique_elements = len(np.unique(element))
        result.metadata['num_unique_elements'] = unique_elements
        if unique_elements == 1:
            result.add_warning("Protein contains only one element type")

        # Check for duplicate positions
        if len(np.unique(pos, axis=0)) < num_atoms:
            result.add_warning("Some atoms have identical positions")

        return result
