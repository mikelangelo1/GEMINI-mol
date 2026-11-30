"""
Tests for protein parser (PDBProteinParser).
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from gemini_mol.data.parsers.protein import AA_NAME_TO_NUMBER, PDBProteinParser


# Sample PDB content for testing
SAMPLE_PDB = """HEADER    TEST PROTEIN
TITLE     SAMPLE PROTEIN FOR TESTING
ATOM      1  N   ALA A   1      10.000  20.000  30.000  1.00 10.00           N
ATOM      2  CA  ALA A   1      11.000  21.000  31.000  1.00 10.00           C
ATOM      3  C   ALA A   1      12.000  22.000  32.000  1.00 10.00           C
ATOM      4  O   ALA A   1      13.000  23.000  33.000  1.00 10.00           O
ATOM      5  CB  ALA A   1      11.500  20.500  30.500  1.00 10.00           C
ATOM      6  N   GLY A   2      14.000  24.000  34.000  1.00 10.00           N
ATOM      7  CA  GLY A   2      15.000  25.000  35.000  1.00 10.00           C
ATOM      8  C   GLY A   2      16.000  26.000  36.000  1.00 10.00           C
ATOM      9  O   GLY A   2      17.000  27.000  37.000  1.00 10.00           O
END
"""

SAMPLE_PDB_WITH_MSE = """HEADER    TEST PROTEIN WITH MSE
ATOM      1  N   MSE A   1      10.000  20.000  30.000  1.00 10.00           N
ATOM      2  CA  MSE A   1      11.000  21.000  31.000  1.00 10.00           C
ATOM      3  C   MSE A   1      12.000  22.000  32.000  1.00 10.00           C
ATOM      4  O   MSE A   1      13.000  23.000  33.000  1.00 10.00           O
ATOM      5  SE  MSE A   1      11.500  20.500  30.500  1.00 10.00          SE
END
"""


class TestPDBProteinParserBasic:
    """Test basic parsing functionality."""

    def test_parse_from_file_path(self):
        """Test parsing PDB from file path."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as f:
            f.write(SAMPLE_PDB)
            f.flush()
            temp_path = f.name

        try:
            parser = PDBProteinParser(temp_path, mode='path')
            assert parser is not None
            assert len(parser.element) > 0
        finally:
            Path(temp_path).unlink()

    def test_parse_from_content(self):
        """Test parsing PDB from content string."""
        parser = PDBProteinParser(SAMPLE_PDB, mode='content')
        assert parser is not None
        assert len(parser.element) > 0

    def test_auto_mode_with_path(self):
        """Test auto mode with file path."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as f:
            f.write(SAMPLE_PDB)
            f.flush()
            temp_path = f.name

        try:
            parser = PDBProteinParser(temp_path, mode='auto')
            assert len(parser.element) > 0
        finally:
            Path(temp_path).unlink()

    def test_auto_mode_with_content(self):
        """Test auto mode with content string."""
        parser = PDBProteinParser(SAMPLE_PDB, mode='auto')
        assert len(parser.element) > 0


class TestPDBProteinParserProperties:
    """Test parser properties."""

    @pytest.fixture
    def parser(self):
        """Create parser for testing."""
        return PDBProteinParser(SAMPLE_PDB, mode='content')

    def test_element_property(self, parser):
        """Test element property returns atomic numbers."""
        elements = parser.element
        assert isinstance(elements, list)
        assert len(elements) == 9  # 9 atoms in sample PDB
        assert all(isinstance(e, int) for e in elements)
        assert all(1 <= e <= 118 for e in elements)  # Valid atomic numbers

    def test_pos_property(self, parser):
        """Test pos property returns 3D coordinates."""
        pos = parser.pos
        assert isinstance(pos, list)
        assert len(pos) == 9
        assert all(len(p) == 3 for p in pos)
        # Check first atom position (positions are stored as numpy arrays)
        np.testing.assert_array_almost_equal(pos[0], [10.0, 20.0, 30.0])

    def test_is_backbone_property(self, parser):
        """Test is_backbone property identifies backbone atoms."""
        is_backbone = parser.is_backbone
        assert isinstance(is_backbone, list)
        assert len(is_backbone) == 9
        # First 4 atoms are backbone (N, CA, C, O)
        assert is_backbone[0] is True  # N
        assert is_backbone[1] is True  # CA
        assert is_backbone[2] is True  # C
        assert is_backbone[3] is True  # O
        assert is_backbone[4] is False  # CB (side chain)

    def test_atom_name_property(self, parser):
        """Test atom_name property."""
        atom_names = parser.atom_name
        assert isinstance(atom_names, list)
        assert len(atom_names) == 9
        assert atom_names[0] == 'N'
        assert atom_names[1] == 'CA'
        assert atom_names[2] == 'C'
        assert atom_names[3] == 'O'

    def test_atom_to_aa_type_property(self, parser):
        """Test atom_to_aa_type maps atoms to amino acid types."""
        aa_types = parser.atom_to_aa_type
        assert isinstance(aa_types, list)
        assert len(aa_types) == 9
        # First 5 atoms are ALA (alanine)
        ala_type = AA_NAME_TO_NUMBER['ALA']
        assert aa_types[0] == ala_type
        assert aa_types[4] == ala_type
        # Next 4 atoms are GLY (glycine)
        gly_type = AA_NAME_TO_NUMBER['GLY']
        assert aa_types[5] == gly_type

    def test_amino_acid_property(self, parser):
        """Test amino_acid property returns residue-level data."""
        amino_acids = parser.amino_acid
        assert isinstance(amino_acids, list)
        # Should have 2 residues (ALA and GLY)
        assert len(amino_acids) >= 2

    def test_molecule_name_property(self, parser):
        """Test molecule_name property."""
        name = parser.molecule_name
        assert isinstance(name, str)
        assert 'SAMPLE PROTEIN' in name

    def test_center_of_mass_property(self, parser):
        """Test center_of_mass calculation (one COM per residue)."""
        com = parser.center_of_mass
        assert isinstance(com, list)
        assert len(com) >= 2  # one per residue
        first = np.asarray(com[0])
        assert first.shape == (3,)
        # First residue (ALA) center should be within its coordinate span
        assert 10.0 <= first[0] <= 13.0
        assert 20.0 <= first[1] <= 23.0
        assert 30.0 <= first[2] <= 33.0


class TestPDBProteinParserBackbonePositions:
    """Test backbone atom position properties."""

    @pytest.fixture
    def parser(self):
        return PDBProteinParser(SAMPLE_PDB, mode='content')

    def test_pos_CA_property(self, parser):
        """Test CA (alpha carbon) positions."""
        pos_ca = parser.pos_CA
        assert isinstance(pos_ca, list)
        assert len(pos_ca) == 2  # 2 residues
        np.testing.assert_array_almost_equal(pos_ca[0], [11.0, 21.0, 31.0])  # ALA CA
        np.testing.assert_array_almost_equal(pos_ca[1], [15.0, 25.0, 35.0])  # GLY CA

    def test_pos_C_property(self, parser):
        """Test C (carbonyl carbon) positions."""
        pos_c = parser.pos_C
        assert isinstance(pos_c, list)
        assert len(pos_c) == 2
        np.testing.assert_array_almost_equal(pos_c[0], [12.0, 22.0, 32.0])

    def test_pos_N_property(self, parser):
        """Test N (nitrogen) positions."""
        pos_n = parser.pos_N
        assert isinstance(pos_n, list)
        assert len(pos_n) == 2
        np.testing.assert_array_almost_equal(pos_n[0], [10.0, 20.0, 30.0])

    def test_pos_O_property(self, parser):
        """Test O (oxygen) positions."""
        pos_o = parser.pos_O
        assert isinstance(pos_o, list)
        assert len(pos_o) == 2
        np.testing.assert_array_almost_equal(pos_o[0], [13.0, 23.0, 33.0])


class TestPDBProteinParserToDictAtom:
    """Test to_dict_atom conversion."""

    @pytest.fixture
    def parser(self):
        return PDBProteinParser(SAMPLE_PDB, mode='content')

    def test_to_dict_atom_returns_dict(self, parser):
        """Test that to_dict_atom returns a dictionary."""
        result = parser.to_dict_atom()
        assert isinstance(result, dict)

    def test_to_dict_atom_required_keys(self, parser):
        """Test that all required keys are present."""
        result = parser.to_dict_atom()
        required_keys = [
            'element', 'molecule_name', 'pos', 'is_backbone',
            'atom_name', 'atom_to_aa_type'
        ]
        for key in required_keys:
            assert key in result, f"Missing required key: {key}"

    def test_to_dict_atom_array_types(self, parser):
        """Test that arrays are numpy arrays with correct dtypes."""
        result = parser.to_dict_atom()

        assert isinstance(result['element'], np.ndarray)
        assert result['element'].dtype == np.int64

        assert isinstance(result['pos'], np.ndarray)
        assert result['pos'].dtype == np.float32
        assert result['pos'].shape == (9, 3)

        assert isinstance(result['is_backbone'], np.ndarray)
        assert result['is_backbone'].dtype == bool

        assert isinstance(result['atom_to_aa_type'], np.ndarray)
        assert result['atom_to_aa_type'].dtype == np.int64

    def test_to_dict_atom_values(self, parser):
        """Test that converted values match properties."""
        result = parser.to_dict_atom()

        # Check element values
        assert len(result['element']) == 9
        assert result['element'][0] == 7  # N
        assert result['element'][1] == 6  # C

        # Check position values
        np.testing.assert_array_almost_equal(
            result['pos'][0], [10.0, 20.0, 30.0]
        )

        # Check backbone flags (numpy bool_, so compare by value not identity)
        assert bool(result['is_backbone'][0]) is True
        assert bool(result['is_backbone'][4]) is False


class TestPDBProteinParserToDictResidue:
    """Test to_dict_residue conversion."""

    @pytest.fixture
    def parser(self):
        return PDBProteinParser(SAMPLE_PDB, mode='content')

    def test_to_dict_residue_returns_dict(self, parser):
        """Test that to_dict_residue returns a dictionary."""
        result = parser.to_dict_residue()
        assert isinstance(result, dict)

    def test_to_dict_residue_required_keys(self, parser):
        """Test that all required keys are present."""
        result = parser.to_dict_residue()
        required_keys = [
            'amino_acid', 'molecule_name', 'center_of_mass',
            'pos_CA', 'pos_C', 'pos_N', 'pos_O'
        ]
        for key in required_keys:
            assert key in result, f"Missing required key: {key}"

    def test_to_dict_residue_array_types(self, parser):
        """Test that arrays are numpy arrays with correct dtypes."""
        result = parser.to_dict_residue()

        assert isinstance(result['amino_acid'], np.ndarray)
        assert result['amino_acid'].dtype == np.int64

        assert isinstance(result['pos_CA'], np.ndarray)
        assert result['pos_CA'].dtype == np.float32

        assert isinstance(result['center_of_mass'], np.ndarray)
        assert result['center_of_mass'].dtype == np.float32

    def test_to_dict_residue_shapes(self, parser):
        """Test array shapes."""
        result = parser.to_dict_residue()

        num_residues = len(result['amino_acid'])
        assert num_residues >= 2  # At least 2 residues

        assert result['pos_CA'].shape == (num_residues, 3)
        assert result['pos_C'].shape == (num_residues, 3)
        assert result['pos_N'].shape == (num_residues, 3)
        assert result['pos_O'].shape == (num_residues, 3)


class TestPDBProteinParserEdgeCases:
    """Test edge cases and error handling."""

    def test_mse_residue_conversion(self):
        """Test that MSE (selenomethionine) is converted to MET."""
        parser = PDBProteinParser(SAMPLE_PDB_WITH_MSE, mode='content')
        aa_types = parser.atom_to_aa_type
        # MSE should be converted to MET
        met_type = AA_NAME_TO_NUMBER['MET']
        assert all(aa_type == met_type for aa_type in aa_types)

    def test_invalid_mode_raises_error(self):
        """Test that invalid mode raises ValueError."""
        with pytest.raises(ValueError):
            PDBProteinParser(SAMPLE_PDB, mode='invalid')

    def test_empty_pdb_handling(self):
        """Empty PDB content (no atoms) raises, matching the codebase-wide
        'No atoms found' convention used by the ligand parser and processors."""
        empty_pdb = "HEADER    EMPTY\nEND\n"
        with pytest.raises(ValueError):
            PDBProteinParser(empty_pdb, mode='content')

    def test_nonexistent_file(self):
        """Test error handling for non-existent file."""
        with pytest.raises((FileNotFoundError, IOError)):
            PDBProteinParser('/nonexistent/file.pdb', mode='path')


class TestPDBProteinParserIntegration:
    """Integration tests for complete workflows."""

    def test_full_parsing_workflow(self):
        """Test complete parsing workflow."""
        # Parse from content
        parser = PDBProteinParser(SAMPLE_PDB, mode='content')

        # Get atom-level dict
        atom_dict = parser.to_dict_atom()
        assert len(atom_dict['element']) == 9

        # Get residue-level dict
        residue_dict = parser.to_dict_residue()
        assert len(residue_dict['amino_acid']) >= 2

        # Verify consistency
        assert atom_dict['molecule_name'] == residue_dict['molecule_name']

    def test_multiple_parsers_independent(self):
        """Test that multiple parser instances are independent."""
        parser1 = PDBProteinParser(SAMPLE_PDB, mode='content')
        parser2 = PDBProteinParser(SAMPLE_PDB_WITH_MSE, mode='content')

        # Parsers should have different data
        aa_types1 = parser1.atom_to_aa_type
        aa_types2 = parser2.atom_to_aa_type

        # Different residue types
        ala_type = AA_NAME_TO_NUMBER['ALA']
        met_type = AA_NAME_TO_NUMBER['MET']
        assert aa_types1[0] == ala_type
        assert aa_types2[0] == met_type
