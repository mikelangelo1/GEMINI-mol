"""
Test advanced docking integration.
"""
import sys
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

# Direct import to avoid package initialization issues
from gemini_mol.utils import docking

class TestDockingUtils:
    @pytest.fixture
    def sample_mol(self):
        """Create a simple molecule with 3D coords."""
        smiles = "CCO"  # Ethanol
        mol = Chem.MolFromSmiles(smiles)
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol)
        return mol

    @pytest.mark.skipif(not docking.MEEKO_AVAILABLE, reason="meeko not installed")
    def test_ligand_preparer(self, sample_mol):
        """Test ligand preparation to PDBQT."""
        preparer = docking.LigandPreparer(sample_mol)
        pdbqt_string = preparer.to_pdbqt_string()
        
        assert pdbqt_string is not None
        assert "REMARK" in pdbqt_string
        assert "ATOM" in pdbqt_string or "HETATM" in pdbqt_string

    def test_box_calculation(self, sample_mol):
        """Test docking box calculation from ligand."""
        center, box_size = docking.calculate_box_from_ligand(sample_mol, buffer=5.0)
        
        assert len(center) == 3
        assert len(box_size) == 3
        assert all(s > 0 for s in box_size)

    def test_box_calculation_no_coords(self):
        """Test that box calculation fails without 3D coords."""
        mol = Chem.MolFromSmiles("CCO")
        
        with pytest.raises(ValueError, match="no 3D coordinates"):
            docking.calculate_box_from_ligand(mol)

if __name__ == "__main__":
    import sys
    sys.exit(pytest.main(["-v", __file__]))
