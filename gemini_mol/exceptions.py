"""
Custom Exceptions for GEMINI-Mol.

This module defines a clear exception hierarchy for error handling throughout
the codebase. All exceptions inherit from GeminiMolException for easy catching.

Error Handling Strategy:
1. Data Loading Errors → DataLoadError (include sample ID)
2. Validation Errors → ValidationError (include validation details)
3. Configuration Errors → ConfigurationError (fail fast at init)
4. Runtime Errors → Re-raise with context

Never silently fail. Always provide actionable error messages.
"""

from typing import List, Optional, Dict, Any


class GeminiMolException(Exception):
    """Base exception for all GEMINI-Mol errors."""
    pass


# Configuration Errors

class ConfigurationError(GeminiMolException):
    """
    Raised when configuration is invalid.

    These errors should be caught at initialization time, before any
    expensive operations begin.
    """

    def __init__(self, message: str, config_name: Optional[str] = None):
        self.config_name = config_name
        if config_name:
            super().__init__(f"Configuration error in {config_name}: {message}")
        else:
            super().__init__(f"Configuration error: {message}")


class ConfigValidationError(ConfigurationError):
    """Raised when configuration validation fails."""

    def __init__(
        self,
        field_name: str,
        value: Any,
        constraint: str,
        config_name: Optional[str] = None
    ):
        self.field_name = field_name
        self.value = value
        self.constraint = constraint
        message = (
            f"Invalid value for '{field_name}': {value}. "
            f"Constraint: {constraint}"
        )
        super().__init__(message, config_name)


# Data Loading Errors

class DataError(GeminiMolException):
    """Base class for data-related errors."""
    pass


class DataLoadError(DataError):
    """
    Raised when data loading fails.

    This should include the sample index and reason to help with debugging.
    """

    def __init__(
        self,
        idx: int,
        reason: str,
        available_attrs: Optional[List[str]] = None,
        data_source: Optional[str] = None
    ):
        self.idx = idx
        self.reason = reason
        self.available_attrs = available_attrs
        self.data_source = data_source

        message = f"Failed to load sample {idx}: {reason}"
        if data_source:
            message = f"Failed to load sample {idx} from {data_source}: {reason}"
        if available_attrs:
            message += f"\n  Available attributes: {', '.join(available_attrs)}"

        super().__init__(message)


class DataValidationError(DataError):
    """
    Raised when data validation fails.

    Provides detailed information about what validations failed.
    """

    def __init__(
        self,
        idx: Optional[int],
        errors: List[str],
        warnings: Optional[List[str]] = None,
        data_type: Optional[str] = None
    ):
        self.idx = idx
        self.errors = errors
        self.warnings = warnings or []
        self.data_type = data_type

        message_parts = []
        if idx is not None:
            if data_type:
                message_parts.append(f"Validation failed for {data_type} sample {idx}")
            else:
                message_parts.append(f"Validation failed for sample {idx}")
        else:
            if data_type:
                message_parts.append(f"Validation failed for {data_type}")
            else:
                message_parts.append("Validation failed")

        message_parts.append(f"\n  Errors:")
        for error in errors:
            message_parts.append(f"    - {error}")

        if warnings:
            message_parts.append(f"\n  Warnings:")
            for warning in warnings:
                message_parts.append(f"    - {warning}")

        super().__init__("\n".join(message_parts))


class DataFormatError(DataError):
    """Raised when data format is incorrect."""

    def __init__(
        self,
        expected_format: str,
        actual_format: str,
        field_name: Optional[str] = None
    ):
        self.expected_format = expected_format
        self.actual_format = actual_format
        self.field_name = field_name

        if field_name:
            message = (
                f"Format mismatch for '{field_name}': "
                f"expected {expected_format}, got {actual_format}"
            )
        else:
            message = f"Format mismatch: expected {expected_format}, got {actual_format}"

        super().__init__(message)


# Model Errors

class ModelError(GeminiMolException):
    """Base class for model-related errors."""
    pass


class ModelConfigurationError(ModelError, ConfigurationError):
    """Raised when model configuration is invalid."""
    pass


class ModelLoadError(ModelError):
    """Raised when model loading fails."""

    def __init__(self, checkpoint_path: str, reason: str):
        self.checkpoint_path = checkpoint_path
        self.reason = reason
        super().__init__(
            f"Failed to load model from {checkpoint_path}: {reason}"
        )


class ModelForwardError(ModelError):
    """Raised when model forward pass fails."""

    def __init__(
        self,
        reason: str,
        batch_info: Optional[Dict[str, Any]] = None
    ):
        self.reason = reason
        self.batch_info = batch_info

        message = f"Model forward pass failed: {reason}"
        if batch_info:
            message += f"\n  Batch info: {batch_info}"

        super().__init__(message)


# Generation Errors

class GenerationError(GeminiMolException):
    """Base class for generation-related errors."""
    pass


class GenerationConfigurationError(GenerationError, ConfigurationError):
    """Raised when generation configuration is invalid."""
    pass


class SamplingError(GenerationError):
    """Raised when sampling fails."""

    def __init__(
        self,
        reason: str,
        timestep: Optional[int] = None,
        sample_idx: Optional[int] = None
    ):
        self.reason = reason
        self.timestep = timestep
        self.sample_idx = sample_idx

        message = f"Sampling failed: {reason}"
        if timestep is not None:
            message += f" at timestep {timestep}"
        if sample_idx is not None:
            message += f" for sample {sample_idx}"

        super().__init__(message)


class RejectionSamplingError(GenerationError):
    """Raised when rejection sampling exceeds max attempts."""

    def __init__(
        self,
        max_attempts: int,
        sample_idx: int,
        uncertainty_scores: Optional[List[float]] = None
    ):
        self.max_attempts = max_attempts
        self.sample_idx = sample_idx
        self.uncertainty_scores = uncertainty_scores

        message = (
            f"Rejection sampling failed for sample {sample_idx}: "
            f"exceeded {max_attempts} attempts"
        )
        if uncertainty_scores:
            message += f"\n  Uncertainty scores: {uncertainty_scores}"

        super().__init__(message)


# Training Errors

class TrainingError(GeminiMolException):
    """Base class for training-related errors."""
    pass


class TrainingConfigurationError(TrainingError, ConfigurationError):
    """Raised when training configuration is invalid."""
    pass


class CheckpointError(TrainingError):
    """Raised when checkpoint operations fail."""

    def __init__(self, operation: str, path: str, reason: str):
        self.operation = operation
        self.path = path
        self.reason = reason
        super().__init__(
            f"Checkpoint {operation} failed for {path}: {reason}"
        )


class ConvergenceError(TrainingError):
    """Raised when training fails to converge."""

    def __init__(
        self,
        reason: str,
        epoch: Optional[int] = None,
        loss: Optional[float] = None
    ):
        self.reason = reason
        self.epoch = epoch
        self.loss = loss

        message = f"Training convergence issue: {reason}"
        if epoch is not None:
            message += f" at epoch {epoch}"
        if loss is not None:
            message += f" (loss: {loss:.4f})"

        super().__init__(message)


# Evaluation Errors

class EvaluationError(GeminiMolException):
    """Base class for evaluation-related errors."""
    pass


class MetricComputationError(EvaluationError):
    """Raised when metric computation fails."""

    def __init__(
        self,
        metric_name: str,
        reason: str,
        sample_idx: Optional[int] = None
    ):
        self.metric_name = metric_name
        self.reason = reason
        self.sample_idx = sample_idx

        message = f"Failed to compute metric '{metric_name}': {reason}"
        if sample_idx is not None:
            message += f" for sample {sample_idx}"

        super().__init__(message)


# Utility Functions

def raise_if_invalid(
    condition: bool,
    error_class: type,
    *args,
    **kwargs
):
    """
    Raise exception if condition is True.

    Usage:
        raise_if_invalid(
            value < 0,
            ConfigValidationError,
            field_name='num_atoms',
            value=value,
            constraint='must be positive'
        )
    """
    if condition:
        raise error_class(*args, **kwargs)


def validate_positive_int(
    value: int,
    field_name: str,
    config_name: Optional[str] = None
):
    """Validate that value is a positive integer."""
    if not isinstance(value, int) or value < 1:
        raise ConfigValidationError(
            field_name=field_name,
            value=value,
            constraint="must be a positive integer",
            config_name=config_name
        )


def validate_float_range(
    value: float,
    field_name: str,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    config_name: Optional[str] = None
):
    """Validate that value is in specified range."""
    if min_val is not None and value < min_val:
        raise ConfigValidationError(
            field_name=field_name,
            value=value,
            constraint=f"must be >= {min_val}",
            config_name=config_name
        )
    if max_val is not None and value > max_val:
        raise ConfigValidationError(
            field_name=field_name,
            value=value,
            constraint=f"must be <= {max_val}",
            config_name=config_name
        )
