import numpy as np
from typing import List, Dict, Union
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from collections import Counter
from ..utils.sascorer import compute_sa_score
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

class ComprehensiveScorer:
    """
    Computes chemical scores and validity metrics for molecules.
    """
    
    def __init__(self):
        # Initialize PAINS filter
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
        self.pains_catalog = FilterCatalog(params)

    def is_pains(self, mol: Chem.Mol) -> bool:
        """Check for PAINS (Pan-Assay Interference Compounds) substructures."""
        if mol is None: return False
        return self.pains_catalog.HasMatch(mol)

    def compute_lipinski_violations(self, mol: Chem.Mol) -> int:
        """Count Lipinski's Rule of 5 violations."""
        if mol is None: return 0
        violations = 0
        if Descriptors.ExactMolWt(mol) > 500: violations += 1
        if Lipinski.NumHDonors(mol) > 5: violations += 1
        if Lipinski.NumHAcceptors(mol) > 10: violations += 1
        if Descriptors.MolLogP(mol) > 5: violations += 1
        return violations

    def score_molecule(self, mol: Chem.Mol) -> Dict[str, float]:
        """Compute set of scalar scores for a single molecule."""
        if mol is None:
            return {}
            
        return {
            "mw": Descriptors.ExactMolWt(mol),
            "logp": Descriptors.MolLogP(mol),
            "qed": Descriptors.qed(mol),
            "sa": compute_sa_score(mol),
            "lipinski_violations": self.compute_lipinski_violations(mol),
            "is_pains": float(self.is_pains(mol)),
            "num_rings": rdMolDescriptors.CalcNumRings(mol),
            "num_rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
            "tpsa": Descriptors.TPSA(mol),
        }

    def score_batch(self, mols: List[Chem.Mol]) -> Dict[str, Dict[str, float]]:
        """
        Score a batch of molecules.
        Returns detailed stats and averages.
        """
        valid_mols = [m for m in mols if m is not None]
        if not valid_mols:
            return {"validity": 0.0}
            
        scores = [self.score_molecule(m) for m in valid_mols]
        
        # Aggregate
        agg_stats = {}
        keys = scores[0].keys()
        for k in keys:
            values = [s[k] for s in scores]
            agg_stats[f"mean_{k}"] = float(np.mean(values))
            agg_stats[f"std_{k}"] = float(np.std(values))
            
        agg_stats["validity"] = len(valid_mols) / len(mols)
        
        return agg_stats
