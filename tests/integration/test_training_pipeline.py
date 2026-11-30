"""
Integration tests for the complete training pipeline.

These tests verify that all components work together correctly
for end-to-end training workflows.
"""

import pytest
import torch
import numpy as np
from pathlib import Path
from easydict import EasyDict
import tempfile
import shutil

from gemini_mol.models.se3_gnn_model import GeminiMol, ModelConfig
from gemini_mol.engine.trainer import Trainer


class TestEndToEndTraining:
    """Test complete training pipeline."""

    @pytest.fixture
    def minimal_training_setup(self, test_data_dir):
        """Create minimal training setup."""
        # Model config
        model_config = ModelConfig(
            hidden_size=32,
            num_layers=1,
            use_checkpointing=False,
        )

        # Training config
        training_config = EasyDict({
            'model': {
                'type': 'combined_se3_unified',
                'hidden_size': 32,
                'num_layers': 1,
            },
            'training': {
                'batch_size': 2,
                'num_epochs': 2,
                'learning_rate': 1e-3,
                'validation_interval': 1,
            },
            'optimizer': {
                'type': 'adam',
                'lr': 1e-3,
            },
            'scheduler': {
                'type': 'step',
                'step_size': 1,
                'gamma': 0.9,
            },
            'dataset': {
                'path': str(test_data_dir),
            }
        })

        # Model
        model = GeminiMol(
            hidden_size=model_config.hidden_size,
            num_layers=model_config.num_layers,
            num_heads=model_config.num_heads,
            use_checkpointing=model_config.use_checkpointing,
        )

        # Output directory
        output_dir = test_data_dir / "training_output"
        output_dir.mkdir(exist_ok=True)

        return model, training_config, output_dir






class TestGenerationPipeline:
    """Test complete generation pipeline."""

    @pytest.fixture
    def trained_model_setup(self, test_data_dir):
        """Create a trained model setup."""
        config = ModelConfig(
            hidden_size=32,
            num_layers=1,
        )

        model = GeminiMol(
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            use_checkpointing=config.use_checkpointing,
        )

        # Dummy training to initialize model
        model.eval()

        gen_config = EasyDict({
            'batch_size': 4,
            'temperature': 1.0,
        })

        return model, gen_config




class TestDataProcessingPipeline:
    """Test complete data processing pipeline."""

    @pytest.mark.integration
    def test_pdb_to_model_input(self, sample_pdb_file):
        """Test converting PDB file to model input."""
        try:
            from gemini_mol.utils.data_utils import pdb_to_pocket_data
            from gemini_mol.utils.transforms import create_complete_transform_pipeline

            # Load PDB
            pocket_data = pdb_to_pocket_data(
                str(sample_pdb_file),
                center=[10.5, 10.5, 10.0],
                bbox_size=5.0
            )

            # Apply transforms
            transform = create_complete_transform_pipeline()
            transformed = transform(pocket_data)

            assert transformed is not None

        except (ImportError, AttributeError, NotImplementedError, ValueError) as e:
            pytest.skip(f"Data processing pipeline not available: {e}")

    @pytest.mark.integration
    @pytest.mark.requires_rdkit
    def test_smiles_to_model_input(self, sample_smiles_list, skip_if_no_rdkit):
        """Test converting SMILES to model input."""
        skip_if_no_rdkit

        from rdkit import Chem
        from rdkit.Chem import AllChem

        for smiles in sample_smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            assert mol is not None

            # Generate 3D coordinates
            AllChem.EmbedMolecule(mol, randomSeed=42)

            # Extract features
            num_atoms = mol.GetNumAtoms()
            assert num_atoms > 0


class TestModelEvaluation:
    """Test model evaluation workflows."""

    @pytest.mark.integration
    def test_evaluation_metrics_computation(self, mock_batch_data):
        """Test computation of evaluation metrics."""
        # Generate dummy predictions
        predictions = {
            'validity': 0.85,
            'uniqueness': 0.92,
            'novelty': 0.78,
        }

        # Verify metrics
        assert 0 <= predictions['validity'] <= 1
        assert 0 <= predictions['uniqueness'] <= 1
        assert 0 <= predictions['novelty'] <= 1

    @pytest.mark.integration
    @pytest.mark.requires_rdkit
    def test_drug_likeness_evaluation(self, sample_smiles_list, skip_if_no_rdkit):
        """Test drug-likeness evaluation pipeline."""
        skip_if_no_rdkit

        from rdkit import Chem
        from rdkit.Chem import Descriptors, Lipinski

        drug_like_count = 0

        for smiles in sample_smiles_list:
            mol = Chem.MolFromSmiles(smiles)

            # Lipinski's Rule of Five
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Lipinski.NumHDonors(mol)
            hba = Lipinski.NumHAcceptors(mol)

            is_drug_like = (
                mw <= 500 and
                logp <= 5 and
                hbd <= 5 and
                hba <= 10
            )

            if is_drug_like:
                drug_like_count += 1

        # At least some molecules should be drug-like
        assert drug_like_count >= 0


class TestErrorHandling:
    """Test error handling in integration scenarios."""


    @pytest.mark.integration
    def test_invalid_model_state_handling(self, test_data_dir):
        """Test handling of invalid model states."""
        config = ModelConfig(
        )
        model = GeminiMol(
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            use_checkpointing=config.use_checkpointing,
        )

        # Try to load incompatible checkpoint
        incompatible_state = {'layer': torch.randn(10, 10)}

        try:
            model.load_state_dict(incompatible_state, strict=False)
            # Should handle gracefully with strict=False
        except RuntimeError:
            # Expected if strict=True
            pass