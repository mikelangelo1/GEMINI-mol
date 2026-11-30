"""
Unit tests for exception hierarchy.
"""

import pytest
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import directly from exceptions module
from gemini_mol.exceptions import *


class TestBaseException:
    """Test base exception."""

    def test_base_exception(self):
        """Test that base exception can be raised."""
        with pytest.raises(GeminiMolException):
            raise GeminiMolException("Test error")


class TestConfigurationErrors:
    """Test configuration-related exceptions."""

    def test_configuration_error(self):
        """Test ConfigurationError."""
        with pytest.raises(ConfigurationError, match="Invalid config"):
            raise ConfigurationError("Invalid config")

    def test_configuration_error_with_name(self):
        """Test ConfigurationError with config name."""
        with pytest.raises(ConfigurationError, match="ModelConfig"):
            raise ConfigurationError("Invalid value", config_name="ModelConfig")

    def test_config_validation_error(self):
        """Test ConfigValidationError."""
        with pytest.raises(ConfigValidationError) as exc_info:
            raise ConfigValidationError(
                field_name="hidden_size",
                value=-1,
                constraint="must be positive"
            )
        assert "hidden_size" in str(exc_info.value)
        assert "must be positive" in str(exc_info.value)


class TestDataErrors:
    """Test data-related exceptions."""

    def test_data_load_error(self):
        """Test DataLoadError."""
        with pytest.raises(DataLoadError) as exc_info:
            raise DataLoadError(
                idx=42,
                reason="Missing protein_pos",
                available_attrs=['x', 'y', 'z']
            )
        assert "sample 42" in str(exc_info.value)
        assert "Missing protein_pos" in str(exc_info.value)
        assert "Available attributes" in str(exc_info.value)

    def test_data_validation_error(self):
        """Test DataValidationError."""
        with pytest.raises(DataValidationError) as exc_info:
            raise DataValidationError(
                idx=10,
                errors=["Empty protein", "Invalid ligand"],
                warnings=["Low quality structure"],
                data_type="ProteinLigand"
            )
        error_str = str(exc_info.value)
        assert "sample 10" in error_str
        assert "Empty protein" in error_str
        assert "Invalid ligand" in error_str
        assert "Low quality structure" in error_str

    def test_data_format_error(self):
        """Test DataFormatError."""
        with pytest.raises(DataFormatError) as exc_info:
            raise DataFormatError(
                expected_format="[N, 3]",
                actual_format="[N, 4]",
                field_name="positions"
            )
        assert "positions" in str(exc_info.value)
        assert "[N, 3]" in str(exc_info.value)


class TestGenerationErrors:
    """Test generation-related exceptions."""

    def test_sampling_error(self):
        """Test SamplingError."""
        with pytest.raises(SamplingError) as exc_info:
            raise SamplingError(
                reason="Diverged",
                timestep=500,
                sample_idx=5
            )
        error_str = str(exc_info.value)
        assert "Diverged" in error_str
        assert "timestep 500" in error_str
        assert "sample 5" in error_str

    def test_rejection_sampling_error(self):
        """Test RejectionSamplingError."""
        with pytest.raises(RejectionSamplingError) as exc_info:
            raise RejectionSamplingError(
                max_attempts=5,
                sample_idx=10,
                uncertainty_scores=[0.9, 0.85, 0.92, 0.88, 0.91]
            )
        error_str = str(exc_info.value)
        assert "exceeded 5 attempts" in error_str
        assert "sample 10" in error_str
        assert "Uncertainty scores" in error_str


class TestTrainingErrors:
    """Test training-related exceptions."""

    def test_checkpoint_error(self):
        """Test CheckpointError."""
        with pytest.raises(CheckpointError) as exc_info:
            raise CheckpointError(
                operation="save",
                path="/path/to/checkpoint.pt",
                reason="Disk full"
            )
        error_str = str(exc_info.value)
        assert "save" in error_str
        assert "/path/to/checkpoint.pt" in error_str
        assert "Disk full" in error_str

    def test_convergence_error(self):
        """Test ConvergenceError."""
        with pytest.raises(ConvergenceError) as exc_info:
            raise ConvergenceError(
                reason="Loss exploded",
                epoch=50,
                loss=1e10
            )
        error_str = str(exc_info.value)
        assert "Loss exploded" in error_str
        assert "epoch 50" in error_str
        assert "loss:" in error_str


class TestUtilityFunctions:
    """Test utility functions."""

    def test_validate_positive_int_valid(self):
        """Test validate_positive_int with valid value."""
        validate_positive_int(10, "num_layers")  # Should not raise

    def test_validate_positive_int_invalid(self):
        """Test validate_positive_int with invalid value."""
        with pytest.raises(ConfigValidationError):
            validate_positive_int(-1, "num_layers")

    def test_validate_float_range_valid(self):
        """Test validate_float_range with valid value."""
        validate_float_range(0.5, "dropout", min_val=0.0, max_val=1.0)

    def test_validate_float_range_below_min(self):
        """Test validate_float_range below minimum."""
        with pytest.raises(ConfigValidationError):
            validate_float_range(-0.1, "dropout", min_val=0.0)

    def test_validate_float_range_above_max(self):
        """Test validate_float_range above maximum."""
        with pytest.raises(ConfigValidationError):
            validate_float_range(1.5, "dropout", max_val=1.0)
