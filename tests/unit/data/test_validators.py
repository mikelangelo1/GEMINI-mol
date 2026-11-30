"""
Tests for validators (ProteinValidator, LigandValidator).
"""

from dataclasses import dataclass

import numpy as np
import pytest

from gemini_mol.data.validators.base import ValidationResult
from gemini_mol.data.validators.ligand import LigandValidator
from gemini_mol.data.validators.protein import ProteinValidator


class TestValidationResult:
    """Test ValidationResult dataclass."""

    def test_creation_valid(self):
        """Test creating a valid result."""
        result = ValidationResult(is_valid=True)
        assert result.is_valid is True
        assert len(result.errors) == 0
        assert len(result.warnings) == 0
        assert len(result.metadata) == 0

    def test_creation_invalid(self):
        """Test creating an invalid result."""
        result = ValidationResult(is_valid=False, errors=["Test error"])
        assert result.is_valid is False
        assert len(result.errors) == 1

    def test_add_error(self):
        """Test adding error changes validity."""
        result = ValidationResult(is_valid=True)
        result.add_error("Test error")
        assert result.is_valid is False
        assert "Test error" in result.errors

    def test_add_warning(self):
        """Test adding warning doesn't change validity."""
        result = ValidationResult(is_valid=True)
        result.add_warning("Test warning")
        assert result.is_valid is True
        assert "Test warning" in result.warnings



class TestProteinValidatorValidData:
    """Test ProteinValidator with valid data."""

    @pytest.fixture
    def validator(self):
        """Create validator for testing."""
        return ProteinValidator()

    @pytest.fixture
    def valid_protein_data(self):
        """Create valid protein data."""
        return {
            'element': np.array([6, 7, 8, 16], dtype=np.int64),
            'pos': np.array([
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [2.0, 2.0, 2.0],
                [3.0, 3.0, 3.0]
            ], dtype=np.float32),
            'is_backbone': np.array([True, True, False, False], dtype=bool),
            'atom_to_aa_type': np.array([1, 1, 2, 2], dtype=np.int64)
        }

    def test_validate_valid_data(self, validator, valid_protein_data):
        """Test that valid data passes validation."""
        result = validator.validate(valid_protein_data)
        assert result.is_valid is True
        assert len(result.errors) == 0

    def test_validate_returns_validation_result(self, validator, valid_protein_data):
        """Test that validate returns ValidationResult."""
        result = validator.validate(valid_protein_data)
        assert isinstance(result, ValidationResult)

    def test_validate_sets_metadata(self, validator, valid_protein_data):
        """Test that validation sets metadata."""
        result = validator.validate(valid_protein_data)
        assert 'num_atoms' in result.metadata
        assert result.metadata['num_atoms'] == 4


class TestProteinValidatorMissingFields:
    """Test ProteinValidator with missing required fields."""

    @pytest.fixture
    def validator(self):
        return ProteinValidator()

    def test_missing_element(self, validator):
        """Test that missing element field fails validation."""
        data = {
            'pos': np.array([[0, 0, 0]], dtype=np.float32),
            'is_backbone': np.array([True], dtype=bool),
            'atom_to_aa_type': np.array([1], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('element' in err.lower() for err in result.errors)

    def test_missing_pos(self, validator):
        """Test that missing pos field fails validation."""
        data = {
            'element': np.array([6], dtype=np.int64),
            'is_backbone': np.array([True], dtype=bool),
            'atom_to_aa_type': np.array([1], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('pos' in err.lower() for err in result.errors)




class TestProteinValidatorEmptyData:
    """Test ProteinValidator with empty data."""

    @pytest.fixture
    def validator(self):
        return ProteinValidator()

    def test_empty_element_array(self, validator):
        """Test that empty element array fails validation."""
        data = {
            'element': np.array([], dtype=np.int64),
            'pos': np.array([], dtype=np.float32).reshape(0, 3),
            'is_backbone': np.array([], dtype=bool),
            'atom_to_aa_type': np.array([], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('empty' in err.lower() for err in result.errors)


class TestProteinValidatorInvalidValues:
    """Test ProteinValidator with invalid values."""

    @pytest.fixture
    def validator(self):
        return ProteinValidator()

    def test_invalid_atomic_number_too_low(self, validator):
        """Test that atomic number < 1 fails validation."""
        data = {
            'element': np.array([0], dtype=np.int64),  # Invalid
            'pos': np.array([[0, 0, 0]], dtype=np.float32),
            'is_backbone': np.array([True], dtype=bool),
            'atom_to_aa_type': np.array([1], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('atomic number' in err.lower() for err in result.errors)

    def test_invalid_atomic_number_too_high(self, validator):
        """Test that atomic number > 118 fails validation."""
        data = {
            'element': np.array([119], dtype=np.int64),  # Invalid
            'pos': np.array([[0, 0, 0]], dtype=np.float32),
            'is_backbone': np.array([True], dtype=bool),
            'atom_to_aa_type': np.array([1], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('atomic number' in err.lower() for err in result.errors)

    def test_invalid_aa_type_negative(self, validator):
        """Test that negative amino acid type fails validation."""
        data = {
            'element': np.array([6], dtype=np.int64),
            'pos': np.array([[0, 0, 0]], dtype=np.float32),
            'is_backbone': np.array([True], dtype=bool),
            'atom_to_aa_type': np.array([-1], dtype=np.int64)  # Invalid
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('amino acid' in err.lower() for err in result.errors)

    def test_invalid_aa_type_too_high(self, validator):
        """Test that amino acid type > 20 fails validation."""
        data = {
            'element': np.array([6], dtype=np.int64),
            'pos': np.array([[0, 0, 0]], dtype=np.float32),
            'is_backbone': np.array([True], dtype=bool),
            'atom_to_aa_type': np.array([21], dtype=np.int64)  # Invalid
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('amino acid' in err.lower() for err in result.errors)

    def test_extreme_coordinates(self, validator):
        """Test that extreme coordinates generate warning."""
        data = {
            'element': np.array([6], dtype=np.int64),
            'pos': np.array([[1500, 0, 0]], dtype=np.float32),  # Large coordinate
            'is_backbone': np.array([True], dtype=bool),
            'atom_to_aa_type': np.array([1], dtype=np.int64)
        }
        result = validator.validate(data)
        # Should be valid but have warning
        assert result.is_valid is True
        assert len(result.warnings) > 0


class TestProteinValidatorArrayShapes:
    """Test ProteinValidator with mismatched array shapes."""

    @pytest.fixture
    def validator(self):
        return ProteinValidator()

    def test_mismatched_pos_shape(self, validator):
        """Test that mismatched pos shape fails validation."""
        data = {
            'element': np.array([6, 7], dtype=np.int64),
            'pos': np.array([[0, 0, 0]], dtype=np.float32),  # Only 1 position for 2 atoms
            'is_backbone': np.array([True, False], dtype=bool),
            'atom_to_aa_type': np.array([1, 1], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False

    def test_wrong_pos_dimensions(self, validator):
        """Test that wrong pos dimensions fail validation."""
        data = {
            'element': np.array([6], dtype=np.int64),
            'pos': np.array([[0, 0]], dtype=np.float32),  # Only 2D
            'is_backbone': np.array([True], dtype=bool),
            'atom_to_aa_type': np.array([1], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('shape mismatch' in err.lower() or 'dim' in err.lower()
                   for err in result.errors)


class TestLigandValidatorValidData:
    """Test LigandValidator with valid data."""

    @pytest.fixture
    def validator(self):
        return LigandValidator()

    @pytest.fixture
    def valid_ligand_data(self):
        """Create valid ligand data."""
        return {
            'element': np.array([6, 6, 8], dtype=np.int64),
            'pos': np.array([
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0]
            ], dtype=np.float32),
            'bond_index': np.array([
                [0, 1, 1, 2],
                [1, 0, 2, 1]
            ], dtype=np.int64),
            'bond_type': np.array([1, 1, 1, 1], dtype=np.int64),
            'smiles': 'CCO'
        }

    def test_validate_valid_data(self, validator, valid_ligand_data):
        """Test that valid data passes validation."""
        result = validator.validate(valid_ligand_data)
        assert result.is_valid is True
        assert len(result.errors) == 0

    def test_validate_returns_validation_result(self, validator, valid_ligand_data):
        """Test that validate returns ValidationResult."""
        result = validator.validate(valid_ligand_data)
        assert isinstance(result, ValidationResult)

    def test_validate_sets_metadata(self, validator, valid_ligand_data):
        """Test that validation sets metadata."""
        result = validator.validate(valid_ligand_data)
        assert 'num_atoms' in result.metadata
        assert result.metadata['num_atoms'] == 3


class TestLigandValidatorMissingFields:
    """Test LigandValidator with missing required fields."""

    @pytest.fixture
    def validator(self):
        return LigandValidator()

    def test_missing_element(self, validator):
        """Test that missing element field fails validation."""
        data = {
            'pos': np.array([[0, 0, 0]], dtype=np.float32),
            'bond_index': np.array([[]], dtype=np.int64).reshape(2, 0),
            'bond_type': np.array([], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('element' in err.lower() for err in result.errors)

    def test_missing_pos(self, validator):
        """Test that missing pos field fails validation."""
        data = {
            'element': np.array([6], dtype=np.int64),
            'bond_index': np.array([[]], dtype=np.int64).reshape(2, 0),
            'bond_type': np.array([], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('pos' in err.lower() for err in result.errors)

    def test_missing_bond_index(self, validator):
        """Test that missing bond_index field fails validation."""
        data = {
            'element': np.array([6], dtype=np.int64),
            'pos': np.array([[0, 0, 0]], dtype=np.float32),
            'bond_type': np.array([], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('bond_index' in err.lower() for err in result.errors)

    def test_missing_bond_type(self, validator):
        """Test that missing bond_type field fails validation."""
        data = {
            'element': np.array([6], dtype=np.int64),
            'pos': np.array([[0, 0, 0]], dtype=np.float32),
            'bond_index': np.array([[]], dtype=np.int64).reshape(2, 0)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('bond_type' in err.lower() for err in result.errors)


class TestLigandValidatorEmptyData:
    """Test LigandValidator with empty data."""

    @pytest.fixture
    def validator(self):
        return LigandValidator()

    def test_empty_element_array(self, validator):
        """Test that empty element array fails validation."""
        data = {
            'element': np.array([], dtype=np.int64),
            'pos': np.array([], dtype=np.float32).reshape(0, 3),
            'bond_index': np.array([[]], dtype=np.int64).reshape(2, 0),
            'bond_type': np.array([], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('empty' in err.lower() for err in result.errors)


class TestLigandValidatorBondValidation:
    """Test LigandValidator bond validation."""

    @pytest.fixture
    def validator(self):
        return LigandValidator()

    def test_invalid_bond_type(self, validator):
        """Test that invalid bond type fails validation."""
        data = {
            'element': np.array([6, 6], dtype=np.int64),
            'pos': np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32),
            'bond_index': np.array([[0, 1], [1, 0]], dtype=np.int64),
            'bond_type': np.array([5, 5], dtype=np.int64)  # Invalid (> 4)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('bond type' in err.lower() for err in result.errors)

    def test_self_loop_bond(self, validator):
        """Test that self-loop bond fails validation."""
        data = {
            'element': np.array([6], dtype=np.int64),
            'pos': np.array([[0, 0, 0]], dtype=np.float32),
            'bond_index': np.array([[0], [0]], dtype=np.int64),  # Self-loop
            'bond_type': np.array([1], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False
        assert any('self-loop' in err.lower() for err in result.errors)

    def test_invalid_bond_index(self, validator):
        """Test that invalid bond index fails validation."""
        data = {
            'element': np.array([6, 6], dtype=np.int64),
            'pos': np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32),
            'bond_index': np.array([[0, 5], [1, 0]], dtype=np.int64),  # Index 5 doesn't exist
            'bond_type': np.array([1, 1], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is False

    def test_disconnected_molecule_warning(self, validator):
        """Test that disconnected molecule generates warning."""
        data = {
            'element': np.array([6, 6, 6], dtype=np.int64),
            'pos': np.array([[0, 0, 0], [1, 0, 0], [5, 5, 5]], dtype=np.float32),
            'bond_index': np.array([[0], [1]], dtype=np.int64),  # Atom 2 disconnected
            'bond_type': np.array([1], dtype=np.int64)
        }
        result = validator.validate(data)
        # May be valid but should have warning
        if result.is_valid:
            assert len(result.warnings) > 0


class TestValidatorsIntegration:
    """Integration tests for validators."""

    def test_protein_validator_comprehensive(self):
        """Test protein validator with comprehensive data."""
        validator = ProteinValidator()
        data = {
            'element': np.array([6, 7, 8, 6, 7], dtype=np.int64),
            'pos': np.array([
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.5, 0.0, 0.0],
                [6.0, 0.0, 0.0]
            ], dtype=np.float32),
            'is_backbone': np.array([True, True, True, False, False], dtype=bool),
            'atom_to_aa_type': np.array([1, 1, 1, 2, 2], dtype=np.int64)
        }
        result = validator.validate(data)
        assert result.is_valid is True
        assert result.metadata['num_atoms'] == 5

    def test_ligand_validator_comprehensive(self):
        """Test ligand validator with comprehensive data."""
        validator = LigandValidator()
        data = {
            'element': np.array([6, 6, 6, 8], dtype=np.int64),
            'pos': np.array([
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.5, 0.0, 0.0]
            ], dtype=np.float32),
            'bond_index': np.array([
                [0, 1, 1, 2, 2, 3],
                [1, 0, 2, 1, 3, 2]
            ], dtype=np.int64),
            'bond_type': np.array([1, 1, 2, 2, 1, 1], dtype=np.int64),
            'smiles': 'CCC=O'
        }
        result = validator.validate(data)
        assert result.is_valid is True
        assert result.metadata['num_atoms'] == 4
