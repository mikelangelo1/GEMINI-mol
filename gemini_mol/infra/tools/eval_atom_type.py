from collections import Counter
from scipy import spatial as sci_spatial
import numpy as np

# ATOM_TYPE_DISTRIBUTION = {
#     6: 1585004,
#     7: 276248,
#     8: 400236,
#     9: 30871,
#     15: 26288,
#     16: 26529,
#     17: 15210,
# }

# Atom type distribution for drug-like molecules from CrossDocked2020.
# Phosphorus (Z=15) excluded: it appears in phospholipids/ATP in the raw dataset
# but is essentially absent from oral small-molecule drugs (Lipinski space).
# Probabilities are renormalized after exclusion.
ATOM_TYPE_DISTRIBUTION = {
    6:  0.6791,   # Carbon  — dominant scaffold element
    7:  0.1184,   # Nitrogen
    8:  0.1715,   # Oxygen
    9:  0.0132,   # Fluorine
    16: 0.0113,   # Sulfur
    17: 0.0065,   # Chlorine
}

# Per-molecule average atom counts (from CrossDocked2020, P excluded).
ATOM_TYPE_RATIO = {
    6:  15.866,   # Carbon
    7:  2.765,    # Nitrogen
    8:  4.006,    # Oxygen
    9:  0.309,    # Fluorine
    16: 0.266,    # Sulfur
    17: 0.152,    # Chlorine
}


def eval_atom_type_distribution(pred_counter: Counter):

    total_num_atoms = sum(pred_counter.values())
    pred_atom_distribution = {}
    for k in ATOM_TYPE_DISTRIBUTION:
        pred_atom_distribution[k] = pred_counter[k] / total_num_atoms
    # print('pred atom distribution: ', pred_atom_distribution)
    # print('ref  atom distribution: ', ATOM_TYPE_DISTRIBUTION)
    js = sci_spatial.distance.jensenshannon(np.array(list(ATOM_TYPE_DISTRIBUTION.values())),
                                            np.array(list(pred_atom_distribution.values())))
    return js, pred_atom_distribution

def eval_atom_type_ratio(atom_type, num_mols):

    pred_atom_ratio = {}
    for k in ATOM_TYPE_RATIO:
        pred_atom_ratio[k] = atom_type[k] / num_mols

    mae = np.abs((np.array(list(ATOM_TYPE_RATIO.values())) - 
                    np.array(list(pred_atom_ratio.values())))).mean()
    return mae, pred_atom_ratio


def get_atom_from_mol(rdmol, idx=None):
    atom_types = []
    if idx is None:
        idx = [i for i in range(len(rdmol.GetAtoms()))]
    for atom_idx in idx:
        atom_type = rdmol.GetAtomWithIdx(atom_idx).GetSymbol() 
        atom_types.append(atom_type)
    return np.array(atom_types)

def get_atom_from_mol_num(rdmol, idx=None):
    atom_types = []
    if idx is None:
        idx = [i for i in range(len(rdmol.GetAtoms()))]
    for atom_idx in idx:
        atom_type = rdmol.GetAtomWithIdx(atom_idx).GetAtomicNum() 
        atom_types.append(atom_type)
    return np.array(atom_types)