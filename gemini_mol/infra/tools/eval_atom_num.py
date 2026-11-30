"""Utils for sampling size of a molecule of a given protein pocket."""

import numpy as np
from scipy import spatial as sc_spatial

from .eval_atom_num_config import CONFIG


def get_space_size(pocket_3d_pos):
    aa_dist = sc_spatial.distance.pdist(pocket_3d_pos, metric='euclidean')
    aa_dist = np.sort(aa_dist)[::-1]
    return np.median(aa_dist[:10])


def _get_bin_idx(space_size):
    bounds = CONFIG['bounds']
    for i in range(len(bounds)):
        if bounds[i] > space_size:
            return i
    return len(bounds)


def sample_atom_num(space_size):
    bin_idx = _get_bin_idx(space_size)
    num_atom_list, prob_list = CONFIG['bins'][bin_idx]
    return np.random.choice(num_atom_list, p=prob_list)


# Empirical CrossDocked ligand-size distribution (heavy atoms), fit from the training set
# (n=120: mean 23.4, median 23). The pocket-conditioned bins above expect TargetDiff's FULL-
# pocket space_size (26-35 A); our 10 A-capped pocket gives ~24 -> always the smallest bin ->
# ~14 atoms (vs real ~23). Sampling from this marginal restores drug-sized molecules.
_SIZE_HIST = {6:0.00833,8:0.01667,9:0.00833,10:0.025,11:0.025,12:0.05833,13:0.01667,14:0.025,
    15:0.01667,16:0.01667,17:0.025,18:0.06667,19:0.00833,20:0.05833,21:0.04167,22:0.05,
    23:0.06667,24:0.05,25:0.00833,26:0.04167,27:0.04167,28:0.04167,29:0.025,30:0.05833,
    31:0.03333,32:0.025,33:0.025,34:0.01667,35:0.025,36:0.00833,38:0.00833,39:0.00833,
    40:0.01667,41:0.00833,42:0.01667,43:0.00833}
_SIZE_VALS = np.array(list(_SIZE_HIST.keys()))
_SIZE_PROBS = np.array(list(_SIZE_HIST.values())); _SIZE_PROBS = _SIZE_PROBS / _SIZE_PROBS.sum()


def sample_atom_num_empirical(space_size=None):
    """Draw a heavy-atom count from the empirical training-ligand size distribution
    (drug-sized, mean ~23). space_size accepted+ignored for a drop-in signature."""
    return int(np.random.choice(_SIZE_VALS, p=_SIZE_PROBS))
