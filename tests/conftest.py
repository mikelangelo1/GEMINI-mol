"""
Pytest configuration and shared fixtures for GEMINI-Mol tests.

This module provides fixtures and utilities for testing GEMINI-Mol components.
"""

import pytest
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple
from easydict import EasyDict
import tempfile
import shutil

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


@pytest.fixture(scope="session")
def test_data_dir():
    """Create a temporary directory for test data."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture(scope="session")
def device():
    """Get available device (cuda or cpu)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def minimal_model_config():
    """Minimal model configuration for testing."""
    return EasyDict({
        'type': 'combined_se3_unified',
        'hidden_size': 64,
        'num_layers': 2,
        'use_checkpointing': False,
        'se3_transformer': {
            'num_atom_types': 74,
            'num_edge_features': 16,
            'num_degrees': 2,
            'div': 2,
            'n_heads': 4,
        },
        'unified_model': {
            'node_input_size': 74,
            'edge_input_size': 16,
            'hidden_size': 64,
            'num_layers': 2,
            'hidden_layers': [64, 64],
        },
        'diffusion': {
            'timesteps': 100,
            'noise_schedule': 'polynomial_2',
            'beta_start': 0.0001,
            'beta_end': 0.02,
            'predict_bond': True,
            'predict_family': True,
        }
    })


@pytest.fixture
def training_config(minimal_model_config, test_data_dir):
    """Complete training configuration for testing."""
    return EasyDict({
        'model': minimal_model_config,
        'training': {
            'batch_size': 2,
            'num_epochs': 2,
            'learning_rate': 1e-4,
            'weight_decay': 0.0,
            'gradient_clip_val': 1.0,
            'validation_interval': 1,
            'checkpoint_interval': 1,
            'mixed_precision': False,
            'gradient_accumulation_steps': 1,
        },
        'optimizer': {
            'type': 'adam',
            'lr': 1e-4,
            'weight_decay': 0.0,
        },
        'scheduler': {
            'type': 'plateau',
            'patience': 5,
            'factor': 0.5,
        },
        'dataset': {
            'name': 'test_dataset',
            'path': str(test_data_dir),
            'max_atoms': 50,
            'interaction_radius': 4.0,
            'k_nearest_neighbors': 32,
        }
    })


@pytest.fixture
def mock_protein_ligand_data():
    """Create mock protein-ligand data for testing."""
    from torch_geometric.data import Data

    # Create protein data
    num_protein_atoms = 20
    num_ligand_atoms = 10

    protein_pos = torch.randn(num_protein_atoms, 3)
    protein_atom_feature = torch.randint(0, 74, (num_protein_atoms,))

    # Create ligand data
    ligand_pos = torch.randn(num_ligand_atoms, 3)
    ligand_atom_feature = torch.randint(0, 74, (num_ligand_atoms,))

    # Create edges (simple fully connected for testing)
    protein_edge_index = torch.combinations(
        torch.arange(num_protein_atoms), r=2
    ).t()
    ligand_edge_index = torch.combinations(
        torch.arange(num_ligand_atoms), r=2
    ).t()

    # Combine positions and features for unified model
    pos = torch.cat([protein_pos, ligand_pos], dim=0)  # Shape: (30, 3)

    # Combine edge indices (offset ligand indices by num_protein_atoms)
    ligand_edge_offset = ligand_edge_index + num_protein_atoms
    edge_index = torch.cat([protein_edge_index, ligand_edge_offset], dim=1)

    # Create edge attributes with correct dimensions (16 features)
    num_edges = edge_index.shape[1]
    edge_attr = torch.randn(num_edges, 16)  # 16 = edge_input_size

    data = Data(
        protein_pos=protein_pos,
        protein_atom_feature=protein_atom_feature,
        protein_edge_index=protein_edge_index,
        ligand_pos=ligand_pos,
        ligand_atom_feature=ligand_atom_feature,
        ligand_edge_index=ligand_edge_index,
        num_nodes=num_protein_atoms + num_ligand_atoms,  # Total nodes for proper batching
        # Unified attributes for model
        pos=pos,
        edge_index=edge_index,
        edge_attr=edge_attr,
    )

    return data


@pytest.fixture
def mock_batch_data(mock_protein_ligand_data):
    """Create a batch of mock protein-ligand data."""
    from torch_geometric.data import Batch

    batch = Batch.from_data_list([
        mock_protein_ligand_data,
        mock_protein_ligand_data
    ])

    return batch


@pytest.fixture
def sample_smiles_list():
    """Sample SMILES strings for testing."""
    return [
        'CCO',  # Ethanol
        'CC(C)O',  # Isopropanol
        'c1ccccc1',  # Benzene
        'CC(=O)O',  # Acetic acid
        'CC(C)(C)O',  # tert-Butanol
        'c1ccc(O)cc1',  # Phenol
    ]


@pytest.fixture
def sample_pdb_file(test_data_dir):
    """Create a minimal PDB file for testing."""
    pdb_content = """ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  ALA A   1      11.000  10.000  10.000  1.00 20.00           C
ATOM      3  C   ALA A   1      11.500  11.000  10.000  1.00 20.00           C
ATOM      4  O   ALA A   1      11.000  12.000  10.000  1.00 20.00           O
ATOM      5  CB  ALA A   1      11.500   9.000  10.000  1.00 20.00           C
END
"""
    pdb_path = test_data_dir / "test_protein.pdb"
    pdb_path.write_text(pdb_content)
    return pdb_path


@pytest.fixture
def mock_checkpoint(test_data_dir, minimal_model_config):
    """Create a mock model checkpoint for testing."""
    checkpoint_path = test_data_dir / "test_checkpoint.pth"

    checkpoint = {
        'epoch': 10,
        'model_state_dict': {},
        'optimizer_state_dict': {},
        'scheduler_state_dict': {},
        'loss': 0.5,
        'config': minimal_model_config,
        'timestamp': '2025-01-15',
    }

    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


@pytest.fixture
def mock_training_history():
    """Create mock training history for testing."""
    return {
        'epochs': list(range(1, 11)),
        'train_loss': [1.0 - 0.08*i for i in range(10)],
        'val_loss': [1.0 - 0.07*i for i in range(10)],
        'learning_rates': [1e-4 * (0.9**i) for i in range(10)],
        'train_accuracy': [0.1 + 0.08*i for i in range(10)],
        'val_accuracy': [0.1 + 0.07*i for i in range(10)],
    }


@pytest.fixture
def skip_if_no_gpu():
    """Skip test if GPU is not available."""
    if not torch.cuda.is_available():
        pytest.skip("GPU not available")


@pytest.fixture
def skip_if_no_rdkit():
    """Skip test if RDKit is not available."""
    try:
        import rdkit
    except ImportError:
        pytest.skip("RDKit not available")


def pytest_configure(config):
    """Configure pytest with custom markers and settings."""
    config.addinivalue_line(
        "markers", "unit: Unit tests for individual components"
    )
    config.addinivalue_line(
        "markers", "integration: Integration tests for complete workflows"
    )
    config.addinivalue_line(
        "markers", "slow: Tests that take significant time to run"
    )
    config.addinivalue_line(
        "markers", "requires_gpu: Tests that require GPU availability"
    )
    config.addinivalue_line(
        "markers", "requires_data: Tests that require real dataset"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers automatically."""
    for item in items:
        # Add unit marker to test files in test_* directories
        if "integration" not in item.nodeid:
            item.add_marker(pytest.mark.unit)

        # Add slow marker to integration tests
        if "integration" in item.nodeid:
            item.add_marker(pytest.mark.slow)
            item.add_marker(pytest.mark.integration)
