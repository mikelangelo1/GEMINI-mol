import rdkit.Chem as Chem
from rdkit.Chem import AllChem
import numpy as np
import copy

def uff_relax(mol, relax_iter=100, use_gpu=False):
    """
    Relax molecule with UFF.
    """
    if mol is None:
        return None
    
    mol = copy.deepcopy(mol)
    try:
        AllChem.SanitizeMol(mol)
        if relax_iter > 0:
            AllChem.UFFOptimizeMolecule(mol, maxIters=relax_iter)
        return mol
    except ValueError:
        return None
    except Exception:
        return None