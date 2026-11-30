"""
Tests for ligand parser (parse_sdf_file).
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from gemini_mol.data.parsers.ligand import parse_sdf_file


# Sample SDF content for testing (benzene molecule)
SAMPLE_SDF_BENZENE = """
  Mrv0541 02231512583D

  6  6  0  0  0  0            999 V2000
    1.2124    0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2124   -0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -1.4000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2124   -0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2124    0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    1.4000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0  0  0  0
  2  3  1  0  0  0  0
  3  4  2  0  0  0  0
  4  5  1  0  0  0  0
  5  6  2  0  0  0  0
  6  1  1  0  0  0  0
M  END
$$$$
"""

# Simpler methane molecule for edge cases
SAMPLE_SDF_METHANE = """
  Mrv0541 02231512583D

  1  0  0  0  0  0            999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
M  END
$$$$
"""

# Water molecule (to test non-organic molecules)
SAMPLE_SDF_WATER = """
  Mrv0541 02231512583D

  1  0  0  0  0  0            999 V2000
    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
M  END
$$$$
"""


class TestParseSdfFileBasic:
    """Test basic SDF parsing functionality."""

    def test_parse_from_file(self):
        """Test parsing SDF from file path."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write(SAMPLE_SDF_BENZENE)
            f.flush()
            temp_path = f.name

        try:
            result = parse_sdf_file(temp_path)
            assert result is not None
            assert isinstance(result, dict)
        finally:
            Path(temp_path).unlink()

    def test_parse_returns_dict(self):
        """Test that parse_sdf_file returns a dictionary."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write(SAMPLE_SDF_BENZENE)
            f.flush()
            temp_path = f.name

        try:
            result = parse_sdf_file(temp_path)
            assert isinstance(result, dict)
        finally:
            Path(temp_path).unlink()

    def test_required_keys_present(self):
        """Test that all required keys are present in output."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write(SAMPLE_SDF_BENZENE)
            f.flush()
            temp_path = f.name

        try:
            result = parse_sdf_file(temp_path)
            required_keys = ['smiles', 'element', 'pos', 'bond_index', 'bond_type', 'center_of_mass']
            for key in required_keys:
                assert key in result, f"Missing required key: {key}"
        finally:
            Path(temp_path).unlink()

    def test_nonexistent_file_raises_error(self):
        """Test that parsing non-existent file raises error."""
        with pytest.raises((FileNotFoundError, IOError, Exception)):
            parse_sdf_file('/nonexistent/file.sdf')


class TestParseSdfFileElement:
    """Test element (atomic number) parsing."""

    @pytest.fixture
    def benzene_data(self):
        """Parse benzene molecule for testing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write(SAMPLE_SDF_BENZENE)
            f.flush()
            temp_path = f.name

        try:
            result = parse_sdf_file(temp_path)
            return result
        finally:
            Path(temp_path).unlink()

    def test_element_is_array(self, benzene_data):
        """Test that element is a numpy array."""
        assert isinstance(benzene_data['element'], np.ndarray)

    def test_element_dtype(self, benzene_data):
        """Test element array dtype."""
        assert benzene_data['element'].dtype == np.int64

    def test_element_values(self, benzene_data):
        """Test element values are correct atomic numbers."""
        elements = benzene_data['element']
        # Benzene has 6 carbon atoms
        assert len(elements) == 6
        # Carbon has atomic number 6
        assert all(e == 6 for e in elements)

    def test_element_range(self, benzene_data):
        """Test that atomic numbers are in valid range."""
        elements = benzene_data['element']
        assert all(1 <= e <= 118 for e in elements)


class TestParseSdfFilePosition:
    """Test position (coordinates) parsing."""

    @pytest.fixture
    def benzene_data(self):
        """Parse benzene molecule for testing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write(SAMPLE_SDF_BENZENE)
            f.flush()
            temp_path = f.name

        try:
            result = parse_sdf_file(temp_path)
            return result
        finally:
            Path(temp_path).unlink()

    def test_pos_is_array(self, benzene_data):
        """Test that pos is a numpy array."""
        assert isinstance(benzene_data['pos'], np.ndarray)

    def test_pos_dtype(self, benzene_data):
        """Test pos array dtype."""
        assert benzene_data['pos'].dtype == np.float32

    def test_pos_shape(self, benzene_data):
        """Test pos array shape."""
        pos = benzene_data['pos']
        assert pos.shape == (6, 3)  # 6 atoms, 3D coordinates

    def test_pos_values(self, benzene_data):
        """Test that position values are reasonable."""
        pos = benzene_data['pos']
        # Check first atom position
        assert len(pos[0]) == 3
        # Positions should be non-zero for most atoms
        assert not np.allclose(pos, 0.0)


class TestParseSdfFileBonds:
    """Test bond parsing (bond_index and bond_type)."""

    @pytest.fixture
    def benzene_data(self):
        """Parse benzene molecule for testing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write(SAMPLE_SDF_BENZENE)
            f.flush()
            temp_path = f.name

        try:
            result = parse_sdf_file(temp_path)
            return result
        finally:
            Path(temp_path).unlink()

    def test_bond_index_is_array(self, benzene_data):
        """Test that bond_index is a numpy array."""
        assert isinstance(benzene_data['bond_index'], np.ndarray)

    def test_bond_index_dtype(self, benzene_data):
        """Test bond_index array dtype."""
        assert benzene_data['bond_index'].dtype == np.int64

    def test_bond_index_shape(self, benzene_data):
        """Test bond_index array shape."""
        bond_index = benzene_data['bond_index']
        # Should be [2, num_edges] for undirected graph
        assert bond_index.shape[0] == 2
        # Benzene has 6 bonds, so 12 edges (bidirectional)
        assert bond_index.shape[1] == 12

    def test_bond_type_is_array(self, benzene_data):
        """Test that bond_type is a numpy array."""
        assert isinstance(benzene_data['bond_type'], np.ndarray)

    def test_bond_type_dtype(self, benzene_data):
        """Test bond_type array dtype."""
        assert benzene_data['bond_type'].dtype == np.int64

    def test_bond_type_length(self, benzene_data):
        """Test bond_type array length matches bond_index."""
        bond_index = benzene_data['bond_index']
        bond_type = benzene_data['bond_type']
        assert len(bond_type) == bond_index.shape[1]

    def test_bond_type_values(self, benzene_data):
        """Test bond_type values are valid."""
        bond_type = benzene_data['bond_type']
        # Bond types should be 1 (single), 2 (double), 3 (triple), or 4 (aromatic)
        assert all(1 <= bt <= 4 for bt in bond_type)

    def test_bond_index_values(self, benzene_data):
        """Test bond_index values are valid atom indices."""
        bond_index = benzene_data['bond_index']
        num_atoms = len(benzene_data['element'])
        # All bond indices should be valid atom indices
        assert np.all(bond_index >= 0)
        assert np.all(bond_index < num_atoms)

    def test_bonds_are_bidirectional(self, benzene_data):
        """Test that bonds are stored bidirectionally."""
        bond_index = benzene_data['bond_index']
        # For each edge (i, j), there should be edge (j, i)
        edges = set()
        for i in range(bond_index.shape[1]):
            src, dst = bond_index[0, i], bond_index[1, i]
            edges.add((src, dst))

        # Check bidirectionality
        for src, dst in list(edges):
            if src != dst:  # Skip self-loops
                assert (dst, src) in edges, f"Edge ({src}, {dst}) not bidirectional"


class TestParseSdfFileSmiles:
    """Test SMILES string generation."""

    @pytest.fixture
    def benzene_data(self):
        """Parse benzene molecule for testing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write(SAMPLE_SDF_BENZENE)
            f.flush()
            temp_path = f.name

        try:
            result = parse_sdf_file(temp_path)
            return result
        finally:
            Path(temp_path).unlink()

    def test_smiles_is_string(self, benzene_data):
        """Test that SMILES is a string."""
        assert isinstance(benzene_data['smiles'], str)

    def test_smiles_not_empty(self, benzene_data):
        """Test that SMILES string is not empty."""
        assert len(benzene_data['smiles']) > 0

    def test_smiles_valid_for_benzene(self, benzene_data):
        """Test that SMILES represents benzene (C6H6)."""
        smiles = benzene_data['smiles']
        # Benzene SMILES should contain 6 carbons
        assert smiles.count('C') + smiles.count('c') == 6


class TestParseSdfFileCenterOfMass:
    """Test center of mass calculation."""

    @pytest.fixture
    def benzene_data(self):
        """Parse benzene molecule for testing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write(SAMPLE_SDF_BENZENE)
            f.flush()
            temp_path = f.name

        try:
            result = parse_sdf_file(temp_path)
            return result
        finally:
            Path(temp_path).unlink()

    def test_center_of_mass_is_array(self, benzene_data):
        """Test that center_of_mass is a numpy array."""
        assert isinstance(benzene_data['center_of_mass'], np.ndarray)

    def test_center_of_mass_dtype(self, benzene_data):
        """Test center_of_mass dtype."""
        assert benzene_data['center_of_mass'].dtype == np.float32

    def test_center_of_mass_shape(self, benzene_data):
        """Test center_of_mass shape."""
        com = benzene_data['center_of_mass']
        assert com.shape == (3,)

    def test_center_of_mass_reasonable(self, benzene_data):
        """Test that center of mass is within molecule bounds."""
        pos = benzene_data['pos']
        com = benzene_data['center_of_mass']

        # Center of mass should be within bounding box
        min_coords = pos.min(axis=0)
        max_coords = pos.max(axis=0)

        assert np.all(com >= min_coords - 1e-6)
        assert np.all(com <= max_coords + 1e-6)


class TestParseSdfFileOptionalFeatures:
    """Test optional features (atom_feature, hybridization)."""

    @pytest.fixture
    def benzene_data(self):
        """Parse benzene molecule for testing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write(SAMPLE_SDF_BENZENE)
            f.flush()
            temp_path = f.name

        try:
            result = parse_sdf_file(temp_path)
            return result
        finally:
            Path(temp_path).unlink()

    def test_atom_feature_present(self, benzene_data):
        """Test that atom_feature is present if available."""
        # May or may not be present depending on implementation
        if 'atom_feature' in benzene_data:
            assert isinstance(benzene_data['atom_feature'], np.ndarray)
            assert benzene_data['atom_feature'].shape[0] == len(benzene_data['element'])

    def test_hybridization_present(self, benzene_data):
        """Test that hybridization is present if available."""
        if 'hybridization' in benzene_data:
            assert isinstance(benzene_data['hybridization'], np.ndarray)
            assert len(benzene_data['hybridization']) == len(benzene_data['element'])


class TestParseSdfFileEdgeCases:
    """Test edge cases and error handling."""

    def test_single_atom_molecule(self):
        """Test parsing single-atom molecule (no bonds)."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write(SAMPLE_SDF_METHANE)
            f.flush()
            temp_path = f.name

        try:
            result = parse_sdf_file(temp_path)
            assert len(result['element']) == 1
            assert result['bond_index'].shape[1] == 0  # No bonds
            assert len(result['bond_type']) == 0
        finally:
            Path(temp_path).unlink()

    def test_invalid_sdf_raises_error(self):
        """Test that invalid SDF content raises error."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write("INVALID SDF CONTENT\n")
            f.flush()
            temp_path = f.name

        try:
            with pytest.raises(Exception):
                parse_sdf_file(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_empty_file_raises_error(self):
        """Test that empty file raises error."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write("")
            f.flush()
            temp_path = f.name

        try:
            with pytest.raises(Exception):
                parse_sdf_file(temp_path)
        finally:
            Path(temp_path).unlink()


class TestParseSdfFileIntegration:
    """Integration tests for complete workflows."""

    def test_full_parsing_workflow(self):
        """Test complete parsing workflow."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f:
            f.write(SAMPLE_SDF_BENZENE)
            f.flush()
            temp_path = f.name

        try:
            # Parse SDF file
            result = parse_sdf_file(temp_path)

            # Verify all components
            assert len(result['element']) == 6
            assert result['pos'].shape == (6, 3)
            assert result['bond_index'].shape[1] > 0
            assert len(result['smiles']) > 0
            assert result['center_of_mass'].shape == (3,)

            # Verify consistency
            num_atoms = len(result['element'])
            assert result['pos'].shape[0] == num_atoms
            assert np.all(result['bond_index'] < num_atoms)

        finally:
            Path(temp_path).unlink()

    def test_multiple_parses_independent(self):
        """Test that multiple parse calls are independent."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f1:
            f1.write(SAMPLE_SDF_BENZENE)
            f1.flush()
            temp_path1 = f1.name

        with tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False) as f2:
            f2.write(SAMPLE_SDF_METHANE)
            f2.flush()
            temp_path2 = f2.name

        try:
            result1 = parse_sdf_file(temp_path1)
            result2 = parse_sdf_file(temp_path2)

            # Different molecules should have different data
            assert len(result1['element']) != len(result2['element'])
            assert result1['smiles'] != result2['smiles']

        finally:
            Path(temp_path1).unlink()
            Path(temp_path2).unlink()
