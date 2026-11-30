## GEMINI-Mol Test Suite

Comprehensive test suite for the GEMINI-Mol framework, designed to ensure code quality, reliability, and Nature journal publication standards.

### Test Structure

```
tests/
├── conftest.py                 # Shared fixtures and configuration
├── test_models/                # Unit tests for model architectures
│   └── test_se3_gnn_model.py
├── test_core/                  # Unit tests for core functionality
│   ├── test_generator.py
│   ├── test_training.py
│   └── test_multi_target.py
├── test_utils/                 # Unit tests for utilities
│   ├── test_data_utils.py
│   └── test_transforms.py
├── test_datasets/              # Unit tests for data loading
├── integration/                # Integration tests
│   └── test_training_pipeline.py
└── fixtures/                   # Test fixtures and mock data
    └── mock_data_generator.py
```

### Running Tests

#### Run all tests
```bash
pytest
```

#### Run only unit tests
```bash
pytest -m unit
```

#### Run only integration tests
```bash
pytest -m integration
```

#### Run with coverage report
```bash
pytest --cov=gemini_mol --cov-report=html
```

#### Run specific test file
```bash
pytest tests/test_models/test_se3_gnn_model.py -v
```

#### Run tests excluding slow tests
```bash
pytest -m "unit and not slow"
```

#### Run tests that require GPU
```bash
pytest -m requires_gpu
```

### Test Markers

- `@pytest.mark.unit`: Unit tests for individual components
- `@pytest.mark.integration`: Integration tests for complete workflows
- `@pytest.mark.slow`: Tests that take significant time to run
- `@pytest.mark.requires_gpu`: Tests that require GPU availability
- `@pytest.mark.requires_data`: Tests that require real dataset
- `@pytest.mark.requires_rdkit`: Tests that require RDKit

### Coverage Goals

- **Overall coverage**: >80%
- **Core modules**: >85%
- **Utils**: >75%
- **Integration tests**: Critical paths covered

### Continuous Integration

Tests are automatically run on:
- Every push to `main` and `develop` branches
- Every pull request
- Manual workflow dispatch

See `.github/workflows/tests.yml` for CI configuration.

### Writing New Tests

#### Unit Test Template

```python
import pytest
from gemini_mol.module import YourClass

class TestYourClass:
    """Test YourClass functionality."""

    @pytest.fixture
    def instance(self):
        """Create instance for testing."""
        return YourClass(param=value)

    @pytest.mark.unit
    def test_method(self, instance):
        """Test specific method."""
        result = instance.method()
        assert result == expected_value
```

#### Integration Test Template

```python
import pytest

class TestWorkflow:
    """Test complete workflow."""

    @pytest.mark.integration
    @pytest.mark.slow
    def test_end_to_end(self):
        """Test complete pipeline."""
        # Setup
        # Execute workflow
        # Verify results
        assert result is not None
```

### Test Data

Test fixtures are provided in `conftest.py`:
- `mock_protein_ligand_data`: Sample molecular data
- `mock_batch_data`: Batch of molecular data
- `sample_pdb_file`: Minimal PDB file
- `training_config`: Training configuration
- `mock_checkpoint`: Model checkpoint

Mock data generators in `fixtures/mock_data_generator.py`:
- `MockMolecularDataGenerator`: Generate molecular structures
- `MockTrainingDataGenerator`: Generate training histories
- `MockSMILESGenerator`: Generate SMILES strings

### Debugging Tests

#### Run with verbose output
```bash
pytest -v -s
```

#### Run specific test with debugging
```bash
pytest tests/test_models/test_se3_gnn_model.py::TestGeminiMol::test_forward_pass_shape -v -s
```

#### Drop into debugger on failure
```bash
pytest --pdb
```

### Performance Testing

Run benchmark tests:
```bash
pytest tests/ -m benchmark --benchmark-only
```

### Code Quality Checks

#### Check formatting
```bash
black --check gemini_mol/ tests/
```

#### Run linter
```bash
flake8 gemini_mol/ tests/
```

#### Check imports
```bash
isort --check gemini_mol/ tests/
```

#### Type checking
```bash
mypy gemini_mol/
```

### Contributing

When adding new features:
1. Write tests first (TDD approach)
2. Ensure tests pass locally
3. Maintain >80% coverage
4. Add appropriate test markers
5. Update this README if needed

### Test Requirements

Install test dependencies:
```bash
pip install -r requirements-test.txt
```

### Troubleshooting

#### Tests fail with "module not found"
```bash
pip install -e .
```

#### CUDA out of memory
```bash
pytest -m "not requires_gpu"
```

#### Tests timeout
```bash
pytest --timeout=300
```

### References

- [pytest documentation](https://docs.pytest.org/)
- [pytest-cov documentation](https://pytest-cov.readthedocs.io/)
- [Testing best practices](https://docs.python-guide.org/writing/tests/)