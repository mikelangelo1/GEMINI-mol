"""GEMINI-Mol Test Suite.

This package contains comprehensive tests for the GEMINI-Mol framework.

Test Structure:
- test_models/: Unit tests for model architectures
- test_core/: Unit tests for core functionality (training, generation)
- test_utils/: Unit tests for utility functions
- test_datasets/: Unit tests for data loading and processing
- integration/: Integration tests for complete workflows
- fixtures/: Shared test fixtures and mock data

Usage:
    # Run all tests
    pytest

    # Run only unit tests
    pytest -m unit

    # Run only integration tests
    pytest -m integration

    # Run with coverage
    pytest --cov=gemini_mol --cov-report=html

    # Run specific test file
    pytest tests/test_models/test_se3_gnn_model.py
"""

__version__ = "0.1.0"
