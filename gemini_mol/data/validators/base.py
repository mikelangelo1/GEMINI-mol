"""
Base validator classes and structures.

Provides common validation framework for all data validators.
"""

from dataclasses import dataclass, field
from typing import List, Any, Dict
from abc import ABC, abstractmethod


@dataclass
class ValidationResult:
    """
    Result of data validation.

    Attributes:
        is_valid: Whether data passed all validations
        errors: List of error messages (validation failures)
        warnings: List of warning messages (quality issues)
        metadata: Additional validation metadata
    """
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        """String representation of validation result."""
        if self.is_valid:
            if self.warnings:
                return f"Valid (with {len(self.warnings)} warnings)"
            return "Valid"
        else:
            return f"Invalid ({len(self.errors)} errors, {len(self.warnings)} warnings)"

    def add_error(self, message: str) -> None:
        """Add an error message and mark as invalid."""
        self.errors.append(message)
        self.is_valid = False

    def add_warning(self, message: str) -> None:
        """Add a warning message."""
        self.warnings.append(message)

    def merge(self, other: 'ValidationResult') -> 'ValidationResult':
        """
        Merge another validation result into this one.

        Args:
            other: Another ValidationResult to merge

        Returns:
            Self for chaining
        """
        self.is_valid = self.is_valid and other.is_valid
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        self.metadata.update(other.metadata)
        return self


class BaseValidator(ABC):
    """
    Abstract base class for data validators.

    All validators should inherit from this class and implement the validate method.
    """

    @abstractmethod
    def validate(self, data: Any) -> ValidationResult:
        """
        Validate data and return result.

        Args:
            data: Data to validate (type depends on validator)

        Returns:
            ValidationResult with validation outcome
        """
        pass

    def _check_required_field(
        self,
        data: Dict,
        field_name: str,
        result: ValidationResult
    ) -> bool:
        """
        Check if required field exists in data.

        Args:
            data: Data dictionary
            field_name: Name of required field
            result: ValidationResult to update

        Returns:
            True if field exists, False otherwise
        """
        if field_name not in data:
            result.add_error(f"Missing required field: '{field_name}'")
            return False
        return True

    def _check_array_not_empty(
        self,
        data: Dict,
        field_name: str,
        result: ValidationResult
    ) -> bool:
        """
        Check if array field is not empty.

        Args:
            data: Data dictionary
            field_name: Name of array field
            result: ValidationResult to update

        Returns:
            True if array is not empty, False otherwise
        """
        if field_name in data:
            if len(data[field_name]) == 0:
                result.add_error(f"Field '{field_name}' is empty")
                return False
        return True

    def _check_arrays_same_length(
        self,
        data: Dict,
        field1: str,
        field2: str,
        result: ValidationResult
    ) -> bool:
        """
        Check if two array fields have the same length.

        Args:
            data: Data dictionary
            field1: Name of first array field
            field2: Name of second array field
            result: ValidationResult to update

        Returns:
            True if arrays have same length, False otherwise
        """
        if field1 in data and field2 in data:
            len1 = len(data[field1])
            len2 = len(data[field2])
            if len1 != len2:
                result.add_error(
                    f"Length mismatch: '{field1}' ({len1}) vs '{field2}' ({len2})"
                )
                return False
        return True

    def _check_array_shape(
        self,
        data: Dict,
        field_name: str,
        expected_shape: tuple,
        result: ValidationResult,
        check_first_dim: bool = False
    ) -> bool:
        """
        Check if array has expected shape.

        Args:
            data: Data dictionary
            field_name: Name of array field
            expected_shape: Expected shape (use None for flexible dimension)
            result: ValidationResult to update
            check_first_dim: Whether to check first dimension

        Returns:
            True if shape matches, False otherwise
        """
        import numpy as np

        if field_name in data:
            array = data[field_name]
            if isinstance(array, np.ndarray):
                actual_shape = array.shape

                # Check number of dimensions
                if len(actual_shape) != len(expected_shape):
                    result.add_error(
                        f"Shape mismatch for '{field_name}': "
                        f"expected {len(expected_shape)}D, got {len(actual_shape)}D"
                    )
                    return False

                # Check each dimension
                for i, (actual, expected) in enumerate(zip(actual_shape, expected_shape)):
                    if expected is None:
                        continue  # Flexible dimension
                    if i == 0 and not check_first_dim:
                        continue  # Skip first dimension check
                    if actual != expected:
                        result.add_error(
                            f"Shape mismatch for '{field_name}' dim {i}: "
                            f"expected {expected}, got {actual}"
                        )
                        return False
        return True
