#!/usr/bin/env python
"""
Standalone test for docking module
"""

from gemini_mol.utils import docking
from rdkit import Chem
from rdkit.Chem import AllChem

def test_box_calculation():
    """Test docking box calculation."""
    print("Testing box calculation...")
    smiles = "CCO"
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol)
    
    center, box_size = docking.calculate_box_from_ligand(mol, buffer=5.0)
    
    assert len(center) == 3
    assert len(box_size) == 3
    assert all(s > 0 for s in box_size)
    print(f"✓ Box calculation: center={center}, size={box_size}")

def test_ligand_preparer():
    """Test ligand preparation (if meeko available)."""
    if not docking.MEEKO_AVAILABLE:
        print("⊘ Skipping ligand preparer test (meeko not available)")
        return
    
    print("Testing ligand preparer...")
    smiles = "CCO"
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol)
    
    preparer = docking.LigandPreparer(mol)
    pdbqt_string = preparer.to_pdbqt_string()
    
    assert pdbqt_string is not None
    assert "REMARK" in pdbqt_string or "ATOM" in pdbqt_string
    print(f"✓ Ligand preparer: generated {len(pdbqt_string)} chars of PDBQT")

def test_no_coords_error():
    """Test that box calculation fails without 3D coords."""
    print("Testing error handling...")
    mol = Chem.MolFromSmiles("CCO")
    
    try:
        docking.calculate_box_from_ligand(mol)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "no 3D coordinates" in str(e)
        print(f"✓ Error handling: {e}")

if __name__ == "__main__":
    print("=" * 60)
    print("Docking Module Tests")
    print("=" * 60)
    print(f"MEEKO available: {docking.MEEKO_AVAILABLE}")
    print(f"VINA available: {docking.VINA_AVAILABLE}")
    print(f"ADT available: {docking.ADT_AVAILABLE}")
    print("=" * 60)
    
    test_box_calculation()
    test_ligand_preparer()
    test_no_coords_error()
    
    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)
