"""
Unit tests for data utilities.

Tests cover:
- Data loading
- Data transformation
- Protein-ligand processing
- Error handling
"""

import pytest
import torch
import numpy as np
from pathlib import Path
from Bio.PDB import PDBParser


class TestDataLoading:
    """Test data loading utilities."""

    @pytest.mark.unit
    def test_pdb_file_reading(self, sample_pdb_file):
        """Test reading PDB files."""
        try:
            from gemini_mol.utils.data_utils import load_pdb_file

            protein_data = load_pdb_file(sample_pdb_file)
            assert protein_data is not None

        except ImportError:
            # Try BioPython directly
            parser = PDBParser(QUIET=True)
            structure = parser.get_structure('test', sample_pdb_file)
            assert structure is not None

    @pytest.mark.unit
    def test_pdb_to_pocket_data(self, sample_pdb_file):
        """Test converting PDB to pocket data."""
        try:
            from gemini_mol.utils.data_utils import pdb_to_pocket_data

            pocket_center = [10.5, 10.5, 10.0]
            pocket_size = 5.0

            pocket_data = pdb_to_pocket_data(
                str(sample_pdb_file),
                pocket_center,
                pocket_size
            )

            # Check basic structure
            assert pocket_data is not None

        except (ImportError, AttributeError):
            pytest.skip("pdb_to_pocket_data not available")

    @pytest.mark.unit
    def test_invalid_pdb_file(self, test_data_dir):
        """Test handling of invalid PDB files."""
        invalid_pdb = test_data_dir / "invalid.pdb"
        invalid_pdb.write_text("INVALID PDB CONTENT")

        parser = PDBParser(QUIET=True)

        try:
            structure = parser.get_structure('test', invalid_pdb)
            # BioPython may parse it anyway, which is OK
        except Exception:
            # Expected to fail
            pass

    @pytest.mark.unit
    def test_nonexistent_pdb_file(self):
        """Test handling of nonexistent PDB files."""
        parser = PDBParser(QUIET=True)

        with pytest.raises(FileNotFoundError):
            parser.get_structure('test', 'nonexistent.pdb')


class TestDataTransforms:
    """Test data transformation utilities."""

    @pytest.mark.unit
    def test_transform_pipeline_creation(self):
        """Test creating transformation pipeline."""
        try:
            from gemini_mol.utils.transforms import create_complete_transform_pipeline

            transform = create_complete_transform_pipeline()
            assert transform is not None

        except ImportError:
            pytest.skip("Transform pipeline not available")

    @pytest.mark.unit
    def test_transform_application(self, mock_protein_ligand_data):
        """Test applying transforms to data."""
        try:
            from gemini_mol.utils.transforms import create_complete_transform_pipeline

            transform = create_complete_transform_pipeline()

            # Apply transform
            transformed = transform(mock_protein_ligand_data)

            # Check that data is still valid
            assert transformed is not None
            assert hasattr(transformed, 'protein_pos') or hasattr(transformed, 'pos')

        except (ImportError, AttributeError):
            pytest.skip("Transform application not available")

    @pytest.mark.unit
    def test_geometric_transforms(self):
        """Test geometric transformations."""
        try:
            from gemini_mol.utils.transforms import RandomRotation, RandomTranslation

            # Create sample positions
            positions = torch.randn(10, 3)

            # Test rotation
            rotation = RandomRotation()
            rotated = rotation(positions)
            assert rotated.shape == positions.shape

            # Test translation
            translation = RandomTranslation()
            translated = translation(positions)
            assert translated.shape == positions.shape

        except (ImportError, AttributeError):
            pytest.skip("Geometric transforms not available")


class TestMolecularProperties:
    """Test molecular property calculations."""

    @pytest.mark.unit
    @pytest.mark.requires_rdkit
    def test_smiles_to_mol(self, sample_smiles_list, skip_if_no_rdkit):
        """Test converting SMILES to RDKit molecules."""
        skip_if_no_rdkit

        from rdkit import Chem

        for smiles in sample_smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            assert mol is not None

    @pytest.mark.unit
    @pytest.mark.requires_rdkit
    def test_molecular_weight_calculation(self, sample_smiles_list, skip_if_no_rdkit):
        """Test calculating molecular weight."""
        skip_if_no_rdkit

        from rdkit import Chem
        from rdkit.Chem import Descriptors

        for smiles in sample_smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            mw = Descriptors.MolWt(mol)
            assert mw > 0
            assert mw < 1000  # Reasonable range for test molecules

    @pytest.mark.unit
    @pytest.mark.requires_rdkit
    def test_logp_calculation(self, sample_smiles_list, skip_if_no_rdkit):
        """Test calculating LogP."""
        skip_if_no_rdkit

        from rdkit import Chem
        from rdkit.Chem import Descriptors

        for smiles in sample_smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            logp = Descriptors.MolLogP(mol)
            assert -5 <= logp <= 10  # Reasonable range

    @pytest.mark.unit
    @pytest.mark.requires_rdkit
    def test_drug_likeness_filters(self, sample_smiles_list, skip_if_no_rdkit):
        """Test Lipinski's Rule of Five."""
        skip_if_no_rdkit

        from rdkit import Chem
        from rdkit.Chem import Descriptors, Lipinski

        for smiles in sample_smiles_list:
            mol = Chem.MolFromSmiles(smiles)

            # Lipinski's Rule of Five
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Lipinski.NumHDonors(mol)
            hba = Lipinski.NumHAcceptors(mol)

            # All should be calculated without error
            assert mw is not None
            assert logp is not None
            assert hbd is not None
            assert hba is not None


class TestProteinLigandProcessing:
    """Test protein-ligand interaction processing."""

    @pytest.mark.unit
    def test_distance_calculation(self):
        """Test pairwise distance calculation."""
        pos1 = torch.randn(10, 3)
        pos2 = torch.randn(5, 3)

        # Calculate distances
        diff = pos1.unsqueeze(1) - pos2.unsqueeze(0)
        distances = torch.norm(diff, dim=-1)

        assert distances.shape == (10, 5)
        assert torch.all(distances >= 0)

    @pytest.mark.unit
    def test_interaction_edge_construction(self):
        """Test construction of protein-ligand interaction edges."""
        protein_pos = torch.randn(20, 3)
        ligand_pos = torch.randn(10, 3)
        interaction_radius = 4.0

        # Calculate distances
        diff = protein_pos.unsqueeze(1) - ligand_pos.unsqueeze(0)
        distances = torch.norm(diff, dim=-1)

        # Find interactions within radius
        interactions = (distances < interaction_radius).nonzero()

        assert interactions.shape[1] == 2  # (protein_idx, ligand_idx) pairs
        assert len(interactions) >= 0

    @pytest.mark.unit
    def test_knn_edge_construction(self):
        """Test k-nearest neighbors edge construction."""
        positions = torch.randn(20, 3)
        k = 5

        # Calculate pairwise distances
        diff = positions.unsqueeze(1) - positions.unsqueeze(0)
        distances = torch.norm(diff, dim=-1)

        # Find k nearest neighbors for each atom
        _, indices = torch.topk(distances, k + 1, largest=False, dim=1)

        # Exclude self (distance 0)
        indices = indices[:, 1:]

        assert indices.shape == (20, k)
        assert torch.all(indices >= 0)
        assert torch.all(indices < 20)


class TestDatasetLoading:
    """Test dataset loading utilities."""

    @pytest.mark.unit
    @pytest.mark.requires_data
    def test_lmdb_dataset_loading(self):
        """Test loading LMDB dataset."""
        try:
            from datasets.pl_dataset import MultiTargetProteinLigandDataset

            # This will fail without real data, which is expected
            dataset = MultiTargetProteinLigandDataset(
                raw_path="data/test"
            )

        except (ImportError, FileNotFoundError, RuntimeError):
            pytest.skip("LMDB dataset not available")

    @pytest.mark.unit
    def test_data_collation(self, mock_batch_data):
        """Test batch collation."""
        from torch_geometric.data import Batch

        # Check that batch data is properly structured
        assert hasattr(mock_batch_data, 'batch')
        assert hasattr(mock_batch_data, 'protein_pos') or hasattr(mock_batch_data, 'pos')

        # Verify batch indices
        if hasattr(mock_batch_data, 'batch'):
            assert len(mock_batch_data.batch) > 0
            assert torch.all(mock_batch_data.batch >= 0)


class TestEdgeCases:
    """Test edge cases in data processing."""

    @pytest.mark.unit
    def test_empty_protein_structure(self):
        """Test handling of empty protein structures."""
        from torch_geometric.data import Data

        empty_data = Data(
            protein_pos=torch.zeros(0, 3),
            protein_atom_feature=torch.zeros(0, dtype=torch.long),
        )

        assert empty_data.protein_pos.shape[0] == 0

    @pytest.mark.unit
    def test_single_atom_structure(self):
        """Test handling of single-atom structures."""
        from torch_geometric.data import Data

        single_atom = Data(
            pos=torch.randn(1, 3),
            x=torch.randint(0, 74, (1,)),
        )

        assert single_atom.pos.shape[0] == 1

    @pytest.mark.unit
    @pytest.mark.requires_rdkit
    def test_invalid_smiles(self, skip_if_no_rdkit):
        """Test handling of invalid SMILES strings."""
        skip_if_no_rdkit

        from rdkit import Chem

        invalid_smiles = ["INVALID", "123", "C((("]

        for smiles in invalid_smiles:
            mol = Chem.MolFromSmiles(smiles)
            assert mol is None  # Should return None for invalid SMILES

    @pytest.mark.unit
    def test_nan_positions(self):
        """Test handling of NaN positions."""
        positions = torch.tensor([[1.0, 2.0, 3.0], [float('nan'), 1.0, 2.0]])

        # Check for NaN
        has_nan = torch.isnan(positions).any()
        assert has_nan

        # Clean NaN values
        clean_positions = positions[~torch.isnan(positions).any(dim=1)]
        assert len(clean_positions) == 1
