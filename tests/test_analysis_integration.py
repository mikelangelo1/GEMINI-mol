import sys
from unittest.mock import MagicMock, patch

# Mock dependencies BEFORE importing gemini_mol
sys.modules["gemini_mol.core.uncertainty_tracker"] = MagicMock()
sys.modules["torch_scatter"] = MagicMock()

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from gemini_mol.analysis.scoring import ComprehensiveScorer
import inspect
import logging
from gemini_mol.analysis.structure import StructuralAnalyzer
from gemini_mol.analysis.geometry import GeometryValidator
from gemini_mol.core.generation import GEMINIMolGenerator, GenerationConfig
import torch

class TestAnalysisTools:
    @pytest.fixture
    def sample_mols(self):
        smiles = [
            "CCO", # Ethanol
            "c1ccccc1", # Benzene
            "CC(=O)Oc1ccccc1C(=O)O" # Aspirin
        ]
        mols = [Chem.MolFromSmiles(s) for s in smiles]
        for m in mols:
            AllChem.EmbedMolecule(m)
        return mols

    def test_scoring(self, sample_mols):
        scorer = ComprehensiveScorer()
        results = scorer.score_batch(sample_mols)
        assert "mean_mw" in results
        assert "mean_qed" in results
        assert "mean_sa" in results
        assert results["validity"] == 1.0
        
        # Test specific values (approximate)
        aspirin_score = scorer.score_molecule(sample_mols[2])
        assert 170 < aspirin_score["mw"] < 190
        assert aspirin_score["num_rings"] == 1

    def test_structure(self, sample_mols):
        results = StructuralAnalyzer.analyze_batch(sample_mols)
        assert "fg_js" in results
        assert "ring_mae" in results
        
        # Benzene has 1 ring of size 6
        benzene_rings = StructuralAnalyzer.analyze_rings([sample_mols[1]])
        assert benzene_rings["ring_distribution"][6] > 0

    def test_geometry(self, sample_mols):
        # Generate 3D coords
        for m in sample_mols:
            AllChem.EmbedMolecule(m)
            
        stats = GeometryValidator.check_stability(sample_mols[0])
        assert 0.0 <= stats["stability_score"] <= 1.0
        
        clashes = GeometryValidator.check_clashes(sample_mols[2])
        assert "internal_clashes" in clashes


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", __file__]))
