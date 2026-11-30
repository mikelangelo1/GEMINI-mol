import numpy as np
from typing import List, Dict, Union
from rdkit import Chem
from scipy import spatial as sci_spatial
from ..infra.tools.eval_ring_type import (
    RING_TYPE_DISTRIBUTION,
    RING_TYPE_RATIO,
    ring_type_from_mol,
    eval_ring_type_ratio,
    eval_ring_type_distribution
)
from collections import Counter

# SMARTS patterns for common functional groups
FG_SMARTS = {
    'c1ccccc1': 'c1ccccc1',  # Benzene
    'NC=O': 'NC=O',          # Amide
    'O=CO': 'O=CO',          # Carboxylic acid / Ester fragment
    'c1ccncc1': 'c1ccncc1',  # Pyridine
    'c1ncc2nc[nH]c2n1': 'c1ncc2nc[nH]c2n1',  # Purine-like (adenine fragment)
    'NS(=O)=O': 'NS(=O)=O',  # Sulfonamide
    'O=P(O)(O)O': 'O=P(O)(O)O',  # Phosphoric acid
    'OCO': 'OCO',            # Ester/Carbonate fragment
    'c1cncnc1': 'c1cncnc1',  # Pyrimidine
    'c1cn[nH]c1': 'c1cn[nH]c1',  # Imidazole
    'O=P(O)O': 'O=P(O)O',    # Phosphonate
    'c1ccc2ccccc2c1': 'c1ccc2ccccc2c1',  # Naphthalene
    'c1ccsc1': 'c1ccsc1',    # Thiophene
    'N=CN': 'N=CN',          # Guanidine fragment
    'NC(N)=O': 'NC(N)=O',    # Guanidine/Urea
    'O=c1cc[nH]c(=O)[nH]1': 'O=c1cc[nH]c(=O)[nH]1',  # Uracil
    'c1ccc2ncccc2c1': 'c1ccc2ncccc2c1',  # Quinoline
    'c1cscn1': 'c1cscn1',    # Thiazole
    'c1ccc2[nH]cnc2c1': 'c1ccc2[nH]cnc2c1',  # Indazole
    'c1c[nH]cn1': 'c1c[nH]cn1',  # Imidazole variant
    'O=[N+][O-]': 'O=[N+][O-]',  # Nitro group
    'O=CNO': 'O=CNO',        # Carbamate fragment
    'NC(=O)O': 'NC(=O)O',    # Carbamate/Urethane
    'O=S=O': 'O=S=O',        # Sulfone/SO2
    'c1ccc2[nH]ccc2c1': 'c1ccc2[nH]ccc2c1'  # Indole
}


FUNCTIONAL_GROUPS_DISTRIBUTION = {
    'c1ccccc1': 0.39202252631956525,
    'NC=O': 0.14653765446491024,
    'O=CO': 0.11915693694663151, 
    'c1ccncc1': 0.045181173066461015,
    'c1ncc2nc[nH]c2n1': 0.03398377483245751,
    'NS(=O)=O': 0.03025330152865709, 
    'O=P(O)(O)O': 0.022272240854661,
    'OCO': 0.01914557813368725, 
    'c1cncnc1': 0.017830347161193513, 
    'c1cn[nH]c1': 0.016153427671263997, 
    'O=P(O)O': 0.015755869218214754, 
    'c1ccc2ccccc2c1': 0.014174602889921145, 
    'c1ccsc1': 0.012955025079063317, 
    'N=CN': 0.012898231014341996, 
    'NC(N)=O': 0.012455835141775921, 
    'O=c1cc[nH]c(=O)[nH]1': 0.012390073593151234, 
    'c1ccc2ncccc2c1': 0.010518858618648779, 
    'c1cscn1': 0.010360433069689307, 
    'c1ccc2[nH]cnc2c1': 0.010348476424484818, 
    'c1c[nH]cn1': 0.008859874096525997, 
    'O=[N+][O-]': 0.008076713835631999, 
    'O=CNO': 0.007404152542879519, 
    'NC(=O)O': 0.007287575252135756, 
    'O=S=O': 0.007099258090165062, 
    'c1ccc2[nH]ccc2c1': 0.0068780601538820235
}


FUNCTIONAL_GROUPS_RATIO = {
    'c1ccccc1': 0.7125401370227701,
    'NC=O': 0.26634683820772914,
    'O=CO': 0.21657964652254463, 
    'c1ccncc1': 0.08212129938008335,
    'c1ncc2nc[nH]c2n1': 0.06176890854463563, 
    'NS(=O)=O': 0.05498840033250569, 
    'O=P(O)(O)O': 0.04048202459020847, 
    'OCO': 0.034799002482926486, 
    'c1cncnc1': 0.03240843869018836, 
    'c1cn[nH]c1': 0.029360469854447263, 
    'O=P(O)O': 0.028637867617096878, 
    'c1ccc2ccccc2c1': 0.025763757966282184, 
    'c1ccsc1': 0.023547053358470474, 
    'N=CN': 0.02344382446742042, 
    'NC(N)=O': 0.02263972573713578, 
    'O=c1cc[nH]c(=O)[nH]1': 0.02252019754749887, 
    'c1ccc2ncccc2c1': 0.019119077242376003, 
    'c1cscn1': 0.01883112296734164, 
    'c1ccc2[nH]cnc2c1': 0.01880939056922584, 
    'c1c[nH]cn1': 0.0161037070038086, 
    'O=[N+][O-]': 0.014680234927223632, 
    'O=CNO': 0.01345778753320982, 
    'NC(=O)O': 0.01324589665158076, 
    'O=S=O': 0.012903611381256893, 
    'c1ccc2[nH]ccc2c1': 0.012501562016114574
}

def get_func_group_from_mol(mol: Chem.Mol) -> List[str]:
    """Extract functional groups using SMARTS matching."""
    fgs = []
    for name, smarts in FG_SMARTS.items():
        pat = Chem.MolFromSmarts(smarts)
        if pat and mol.HasSubstructMatch(pat):
            # We'll count all unique matches
            matches = mol.GetSubstructMatches(pat)
            fgs.extend([name] * len(matches))
    return fgs

class StructuralAnalyzer:
    """
    Analyzes structural properties of generated molecules:
    - Functional Group Distribution
    - Ring Type Distribution
    """
    
    @staticmethod
    def analyze_functional_groups(mols: List[Chem.Mol]) -> Dict[str, Union[float, Dict]]:
        """
        Compare functional group distribution against reference.
        """
        fg_counter = Counter()
        total_mols = len(mols)
        
        for mol in mols:
            if mol is None: continue
            fgs = get_func_group_from_mol(mol)
            fg_counter.update(fgs)
            
        # Distribution (Jensen-Shannon)
        # Normalize
        total_fgs = sum(fg_counter.values())
        if total_fgs == 0:
            return {
                "fg_js_divergence": 1.0, "fg_mae": 0.0, 
                "fg_distribution": {}, "fg_ratio": {}
            }
            
        pred_dist = {k: v / total_fgs for k, v in fg_counter.items()}
        
        # Align keys for JSD
        all_keys = set(FUNCTIONAL_GROUPS_DISTRIBUTION.keys()) | set(pred_dist.keys())
        p = np.array([FUNCTIONAL_GROUPS_DISTRIBUTION.get(k, 0.0) for k in all_keys])
        q = np.array([pred_dist.get(k, 0.0) for k in all_keys])
        
        js_div = sci_spatial.distance.jensenshannon(p, q)
        
        # Ratio (MAE)
        pred_ratio = {k: v / total_mols for k, v in fg_counter.items()}
        all_ratio_keys = set(FUNCTIONAL_GROUPS_RATIO.keys()) | set(pred_ratio.keys())
        r_ref = np.array([FUNCTIONAL_GROUPS_RATIO.get(k, 0.0) for k in all_ratio_keys])
        r_pred = np.array([pred_ratio.get(k, 0.0) for k in all_ratio_keys])
        
        mae = float(np.mean(np.abs(r_ref - r_pred)))
        
        return {
            "fg_js_divergence": js_div,
            "fg_mae": mae,
            "fg_distribution": pred_dist,
            "fg_ratio": pred_ratio
        }

    @staticmethod
    def analyze_rings(mols: List[Chem.Mol]) -> Dict[str, Union[float, Dict]]:
        """
        Compare ring size distribution against reference.
        """
        ring_counter = Counter()
        total_mols = len(mols)
        
        for mol in mols:
            if mol is None: continue
            rings = ring_type_from_mol(mol)
            ring_counter.update(rings)
            
        # Distribution (Jensen-Shannon)
        # We need to wrap eval_ring_type_distribution as it expects specific input
        try:
            js_div, dist = eval_ring_type_distribution(ring_counter)
        except Exception:
            js_div, dist = 1.0, {}
        
        # Ratio (MAE)
        try:
            mae, ratio = eval_ring_type_ratio(ring_counter, total_mols)
        except Exception:
            mae, ratio = 0.0, {}
        
        return {
            "ring_js_divergence": js_div,
            "ring_mae": mae,
            "ring_distribution": dist,
            "ring_ratio": ratio
        }

    @classmethod
    def analyze_batch(cls, mols: List[Chem.Mol]) -> Dict[str, float]:
        """
        Run all structural analyses on a batch of molecules.
        Returns a flat dictionary of metrics.
        """
        valid_mols = [m for m in mols if m is not None]
        if not valid_mols:
            return {}
            
        fg_results = cls.analyze_functional_groups(valid_mols)
        ring_results = cls.analyze_rings(valid_mols)
        
        return {
            "fg_js": fg_results["fg_js_divergence"],
            "fg_mae": fg_results["fg_mae"],
            "ring_js": ring_results["ring_js_divergence"],
            "ring_mae": ring_results["ring_mae"]
        }
