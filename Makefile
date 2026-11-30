.PHONY: help env install install-dev format lint type-check test test-fast test-cov clean

help:
	@echo "Setup:"
	@echo "  env          Create the gemini-mol conda environment"
	@echo "  install      Install the package in editable mode"
	@echo "  install-dev  Install with development dependencies"
	@echo ""
	@echo "Development:"
	@echo "  format       Format with black and isort"
	@echo "  lint         Run flake8 and check formatting"
	@echo "  type-check   Run mypy"
	@echo ""
	@echo "Testing:"
	@echo "  test         Run the full test suite"
	@echo "  test-fast    Skip tests marked slow"
	@echo "  test-cov     Run tests and write a coverage report"
	@echo ""
	@echo "  clean        Remove build and cache artefacts"

env:
	conda env create -f environment.yml

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

format:
	black gemini_mol/ tests/
	isort gemini_mol/ tests/

lint:
	flake8 gemini_mol/ tests/
	black --check gemini_mol/ tests/
	isort --check-only gemini_mol/ tests/

type-check:
	mypy gemini_mol/

test:
	pytest tests/

test-fast:
	pytest tests/ -m "not slow"

test-cov:
	pytest tests/ --cov=gemini_mol --cov-report=term-missing --cov-report=html

clean:
	rm -rf build/ dist/ *.egg-info/ .pytest_cache/ .mypy_cache/ .ruff_cache/ htmlcov/ .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete
