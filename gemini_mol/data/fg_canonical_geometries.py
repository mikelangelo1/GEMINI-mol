"""
Canonical 3D geometries for functional groups.

These are ideal reference structures for each functional group,
used to compute local coordinate frames and compare generated geometries.

"""

import numpy as np
from typing import Dict, Tuple, List

# Canonical 3D Geometries (Local Coordinates)

# Each entry is the ideal 3D structure of a functional group
# in its local coordinate frame (centered, aligned with axes)
CANONICAL_FG_GEOMETRIES: Dict[str, np.ndarray] = {
    # Aromatic rings
    'benzene': np.array([
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [1.4240885e+00, 3.2211587e-06, -3.3623166e-09],
        [2.1135716e+00, 1.2386608e+00, -6.4423205e-09],
        [1.3997321e+00, 2.4507318e+00, -1.7551119e-03],
        [-1.7316423e-02, 2.4402189e+00, 1.9860952e-03],
        [-7.3666584e-01, 1.2096317e+00, 4.4099120e-03]
    ]),

    'naphthalene': np.array([
        [1.54412305e+00, -2.42566204e+00, 1.41560715e-02],
        [2.12373185e+00, -1.18394232e+00, 3.58870625e-02],
        [1.40465021e+00, -1.07177857e-06, 4.26662154e-08],
        [0.00000000e+00, 0.00000000e+00, 0.00000000e+00],
        [-7.28550494e-01, 1.18119359e+00, -1.40062184e-08],
        [-2.13387179e+00, 1.06518233e+00, 3.23995315e-02],
        [-2.76921010e+00, -1.83482930e-01, 4.93016280e-02],
        [-2.01637530e+00, -1.34843826e+00, 3.16502526e-02],
        [-6.17347598e-01, -1.27447486e+00, 1.64936502e-02],
        [1.37279838e-01, -2.43728018e+00, 6.21971965e-04]
    ]),

    # Nitrogen heterocycles (5-membered)
    'pyrazole': np.array([
        [4.0523776e-01, 2.2304873e+00, -3.2621799e-03],
        [-5.6663048e-01, 1.2727686e+00, -1.3783449e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [1.3395047e+00, -7.9732285e-07, -1.6141882e-08],
        [1.9744844e+00, 1.5601634e+00, -9.0988548e-03]
    ]),

    'imidazole': np.array([
        [6.8081367e-01, 2.0783560e+00, 3.3529854e-04],
        [1.7391207e+00, 1.2603132e+00, -3.9665755e-03],
        [1.3033508e+00, -7.1308841e-07, 4.5281467e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-4.2045051e-01, 1.1778128e+00, -4.0583359e-10]
    ]),

    # Nitrogen heterocycles (6-membered)
    'pyridine': np.array([
        [1.37011969e+00, 2.39376855e+00, 1.33044785e-02],
        [2.06607842e+00, 1.18120992e+00, 4.58217319e-03],
        [1.34387732e+00, -1.14445652e-06, -9.25844290e-09],
        [0.00000000e+00, 0.00000000e+00, 0.00000000e+00],
        [-7.00914502e-01, 1.15587246e+00, 4.45180603e-08],
        [-1.73232500e-02, 2.36040950e+00, 8.59577022e-03]
    ]),

    'pyrimidine': np.array([
        [1.5145210e+00, 2.4729097e+00, 2.6813976e-03],
        [2.1850412e+00, 1.1713032e+00, 3.9325543e-03],
        [1.3681470e+00, -8.1296116e-07, -2.6373543e-09],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-5.9812105e-01, 1.2270370e+00, -5.8228187e-09],
        [8.9228414e-02, 2.4227960e+00, -3.0961825e-04]
    ]),

    # Fused heterocycles
    'purine': np.array([
        [1.5020185e+00, -2.3377581e+00, 6.4161294e-03],
        [1.5448210e-01, -2.4254203e+00, 6.3124686e-03],
        [-6.5072495e-01, -1.3295950e+00, 4.1664611e-03],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-3.9226124e-01, 1.2869059e+00, -9.5980605e-03],
        [7.3466456e-01, 2.0470557e+00, -4.0619890e-03],
        [1.8373545e+00, 1.2652516e+00, 7.1828481e-08],
        [1.4695843e+00, 2.8624222e-06, -9.8541051e-09],
        [2.1551018e+00, -1.1650884e+00, 1.2827838e-03]
    ]),

    'quinoline': np.array([
        [1.3935138e+00, -2.4145918e+00, -1.0479354e-02],
        [2.0949528e+00, -1.2083864e+00, -5.5506798e-03],
        [1.3944259e+00, -9.9278418e-07, -1.4673006e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-6.3385123e-01, 1.1860133e+00, -2.5995305e-08],
        [-1.9745741e+00, 1.2596711e+00, 1.8347029e-02],
        [-2.7505300e+00, 9.7616576e-02, 9.9600153e-03],
        [-2.1245024e+00, -1.1483130e+00, 2.8943897e-03],
        [-7.1820021e-01, -1.2020283e+00, 8.7703671e-03],
        [-4.4168527e-03, -2.4101276e+00, -7.5139087e-03]
    ]),

    'benzimidazole': np.array([
        [1.5251875e+00, 4.0114331e+00, 1.3904485e-02],
        [2.7861328e+00, 3.3238072e+00, 1.5742850e-02],
        [2.7466881e+00, 1.9067889e+00, 5.6191222e-03],
        [1.5184653e+00, 1.3029400e+00, 6.8266282e-04],
        [1.3276662e+00, -9.7461202e-07, 3.3128686e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-5.9289843e-01, 1.1572580e+00, -2.1702704e-08],
        [3.7167004e-01, 2.0006442e+00, 6.8632864e-05],
        [3.0692232e-01, 3.3443043e+00, 3.2712501e-03]
    ]),

    'indole': np.array([
        [-2.7379730e+00, -6.1313069e-01, -1.6489333e-02],
        [-2.3211720e+00, 7.2890872e-01, -9.0531819e-03],
        [-9.5072848e-01, 1.0387094e+00, 1.6684453e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [1.3913009e+00, -1.8428735e-06, -1.6135573e-08],
        [1.8455765e+00, -1.3102920e+00, -6.3695363e-03],
        [7.8763163e-01, -2.1765461e+00, -1.6169764e-02],
        [-3.9652774e-01, -1.3720552e+00, -1.5983881e-02],
        [-1.7835701e+00, -1.6508858e+00, -2.4462869e-02]
    ]),

    # Sulfur heterocycles
    'thiophene': np.array([
        [1.0164967e+00, 2.2223465e+00, -6.0588024e-03],
        [2.1212270e+00, 1.3226849e+00, 1.3081569e-04],
        [1.6782043e+00, -3.6027177e-07, -1.2872988e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-2.6360339e-01, 1.6602657e+00, 1.2638338e-08]
    ]),

    'thiazole': np.array([
        [1.2278360e+00, 2.2702277e+00, -1.7526456e-03],
        [-5.1260591e-02, 1.7351604e+00, -4.0630382e-03],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [1.7148535e+00, 3.3378169e-06, 2.6033945e-08],
        [2.1962311e+00, 1.2527363e+00, -6.7744622e-08]
    ]),

    # Oxygen-containing groups
    'amide': np.array([
        [1.3342621e+00, -1.3039464e-06, 4.1004569e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-6.6582835e-01, 1.0330945e+00, 9.5496944e-10]
    ]),

    'carboxyl': np.array([
        [1.2248449e+00, -1.3015033e-06, -1.5363327e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-6.8171293e-01, 1.0178998e+00, 4.0344048e-09]
    ]),

    'acetal': np.array([
        [1.4267797e+00, -7.9549136e-07, 3.0697720e-09],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-5.4514164e-01, 1.3195761e+00, 4.5638444e-09]
    ]),

    'uracil': np.array([
        [2.0187006e+00, -1.0418707e+00, 1.4584361e-01],
        [1.3934289e+00, -1.5675328e-06, 3.0231604e-09],
        [1.9952943e+00, 1.2831430e+00, -1.8550850e-01],
        [1.2166989e+00, 2.3572257e+00, -2.6154408e-01],
        [-1.5913464e-01, 2.3015330e+00, -2.4406049e-01],
        [-8.2882488e-01, 1.1066428e+00, 1.0077201e-09],
        [-2.0480485e+00, 1.0099140e+00, 6.3092418e-02],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00]
    ]),

    # Nitrogen-containing groups
    'sulfonamide': np.array([
        [1.6588922e+00, -6.0804268e-07, 5.9788363e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-3.8918197e-01, 1.3683970e+00, 1.4697889e-08],
        [-4.3756092e-01, -8.0007267e-01, 1.0797077e+00]
    ]),

    'guanidine': np.array([
        [1.3017024e+00, -1.2857465e-06, 7.1369186e-09],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-7.2127104e-01, 1.0905267e+00, 4.0298573e-09]
    ]),

    'urea': np.array([
        [1.8868992e+00, -1.2696590e+00, -3.4172747e-03],
        [1.3645501e+00, 4.2852048e-06, 6.1336891e-09],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [2.0595088e+00, 9.9724209e-01, 2.9478201e-08]
    ]),

    'hydroxamic_acid': np.array([
        [1.2190571e+00, -1.6208373e-06, 1.4538045e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-8.8246638e-01, 9.7450632e-01, 1.2864348e-08],
        [-2.1573081e+00, 5.0287992e-01, -6.4420722e-02]
    ]),

    'carbamate': np.array([
        [1.3491534e+00, -1.4460659e-06, -7.0228339e-09],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-7.0059073e-01, 1.0193076e+00, -3.8944222e-08],
        [-6.2239188e-01, -1.2245626e+00, 5.1121488e-02]
    ]),

    'nitro': np.array([
        [1.2286342e+00, -9.3281380e-07, -2.8104523e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-6.0626364e-01, 1.1039269e+00, -9.4696020e-09]
    ]),

    # Phosphorus-containing groups
    'phosphate': np.array([
        [1.5893636e+00, -6.3171228e-07, -2.4263954e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-4.7894573e-01, 1.4797467e+00, 3.5216544e-08],
        [-5.3230500e-01, -7.3022610e-01, -1.3084352e+00],
        [-5.6151181e-01, -7.7315265e-01, 1.2685354e+00]
    ]),

    'phosphonate': np.array([
        [1.5576512e+00, -1.1505417e-06, -1.1217253e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-3.2980326e-01, 7.9540849e-01, 1.3523443e+00],
        [-5.8177936e-01, 5.7761621e-01, -1.3523414e+00],
        [-4.5579131e-01, 6.8651235e-01, 1.4500000e-06]
    ]),

    # Other groups
    'sulfone': np.array([
        [1.4988475e+00, -9.1360278e-07, -1.0043635e-08],
        [0.0000000e+00, 0.0000000e+00, 0.0000000e+00],
        [-6.5890151e-01, 1.3773243e+00, 2.0429866e-08]
    ]),
}

# Frame Atom Definitions

# For each FG, which atoms define the local coordinate frame
# Format: {'center': int, 'p1': int, 'p2': int}
# - center: atom index for frame origin
# - p1, p2: atom indices to define axes
FG_FRAME_ATOMS: Dict[str, Dict[str, int]] = {
    # Aromatic rings
    'benzene': {'center': 0, 'p1': 1, 'p2': 2},
    'naphthalene': {'center': 3, 'p1': 2, 'p2': 4},

    # Nitrogen heterocycles (5-membered)
    'pyrazole': {'center': 2, 'p1': 3, 'p2': 4},
    'imidazole': {'center': 3, 'p1': 2, 'p2': 1},

    # Nitrogen heterocycles (6-membered)
    'pyridine': {'center': 3, 'p1': 2, 'p2': 4},
    'pyrimidine': {'center': 3, 'p1': 2, 'p2': 4},

    # Fused heterocycles
    'purine': {'center': 3, 'p1': 7, 'p2': 6},
    'quinoline': {'center': 3, 'p1': 2, 'p2': 4},
    'benzimidazole': {'center': 5, 'p1': 4, 'p2': 6},
    'indole': {'center': 3, 'p1': 4, 'p2': 2},

    # Sulfur heterocycles
    'thiophene': {'center': 3, 'p1': 2, 'p2': 4},
    'thiazole': {'center': 2, 'p1': 3, 'p2': 1},

    # Oxygen-containing groups
    'amide': {'center': 1, 'p1': 0, 'p2': 2},
    'carboxyl': {'center': 1, 'p1': 0, 'p2': 2},
    'acetal': {'center': 1, 'p1': 0, 'p2': 2},
    'uracil': {'center': 7, 'p1': 1, 'p2': 5},

    # Nitrogen-containing groups
    'sulfonamide': {'center': 1, 'p1': 0, 'p2': 2},
    'guanidine': {'center': 1, 'p1': 0, 'p2': 2},
    'urea': {'center': 2, 'p1': 1, 'p2': 3},
    'hydroxamic_acid': {'center': 1, 'p1': 0, 'p2': 2},
    'carbamate': {'center': 1, 'p1': 0, 'p2': 2},
    'nitro': {'center': 1, 'p1': 0, 'p2': 2},

    # Phosphorus-containing groups
    'phosphate': {'center': 1, 'p1': 0, 'p2': 2},
    'phosphonate': {'center': 1, 'p1': 0, 'p2': 2},

    # Other groups
    'sulfone': {'center': 1, 'p1': 0, 'p2': 2},
}

# Utility Functions

def get_canonical_geometry(fg_name: str) -> np.ndarray:
    """
    Get canonical 3D geometry for a functional group.

    Args:
        fg_name: Functional group name (e.g., 'benzene')

    Returns:
        Array of shape [num_atoms, 3] with ideal coordinates

    Raises:
        KeyError: If fg_name not found
    """
    if fg_name not in CANONICAL_FG_GEOMETRIES:
        raise KeyError(f"No canonical geometry for FG: {fg_name}")
    return CANONICAL_FG_GEOMETRIES[fg_name].copy()


def get_frame_atoms(fg_name: str) -> Dict[str, int]:
    """
    Get frame-defining atom indices for a functional group.

    Args:
        fg_name: Functional group name

    Returns:
        Dictionary with keys 'center', 'p1', 'p2'

    Raises:
        KeyError: If fg_name not found
    """
    if fg_name not in FG_FRAME_ATOMS:
        raise KeyError(f"No frame definition for FG: {fg_name}")
    return FG_FRAME_ATOMS[fg_name].copy()


def get_num_fg_atoms(fg_name: str) -> int:
    """Get number of atoms in a functional group."""
    return len(get_canonical_geometry(fg_name))


def get_all_fg_names() -> List[str]:
    """Get list of all functional groups with canonical geometries."""
    return list(CANONICAL_FG_GEOMETRIES.keys())


def validate_canonical_geometries():
    """
    Validate that all FGs have both geometries and frame definitions.

    Raises:
        ValueError: If inconsistencies found
    """
    geom_fgs = set(CANONICAL_FG_GEOMETRIES.keys())
    frame_fgs = set(FG_FRAME_ATOMS.keys())

    if geom_fgs != frame_fgs:
        missing_frames = geom_fgs - frame_fgs
        missing_geoms = frame_fgs - geom_fgs

        errors = []
        if missing_frames:
            errors.append(f"FGs with geometry but no frame: {missing_frames}")
        if missing_geoms:
            errors.append(f"FGs with frame but no geometry: {missing_geoms}")

        raise ValueError("\n".join(errors))

    # Validate frame atom indices
    for fg_name, frame_def in FG_FRAME_ATOMS.items():
        geometry = CANONICAL_FG_GEOMETRIES[fg_name]
        num_atoms = len(geometry)

        for key in ['center', 'p1', 'p2']:
            idx = frame_def[key]
            if idx >= num_atoms:
                raise ValueError(
                    f"FG '{fg_name}': frame atom '{key}'={idx} "
                    f"out of range (num_atoms={num_atoms})"
                )

    return True


# Run validation on import
try:
    validate_canonical_geometries()
except ValueError as e:
    import logging
    logger = logging.getLogger(__name__)
    logger.warning(f"Canonical geometry validation failed: {e}")


# Completion: per-FG ELEMENTS (the templates above store only coordinates).
# Elements are attached in the canonical atom order (which matches the FG SMARTS
# and thus FunctionalGroupDetector match tuples), so a fragment's atoms are fully
# determined by (type, frame) at generation. Frames are left as-is: they are
# centred on the template's center ATOM, so the geometries and FG_FRAME_ATOMS must
# stay paired (recomputing frame atoms would offset the template — do not).

FG_ELEMENTS: Dict[str, List[int]] = {}


def _fg_atomic_numbers(fg_name: str):
    from .functional_groups import FUNCTIONAL_GROUP_SMARTS  # lazy: avoid import cycle
    from rdkit import Chem
    s = FUNCTIONAL_GROUP_SMARTS.get(fg_name)
    if s is None:
        return None
    m = Chem.MolFromSmiles(s) or Chem.MolFromSmarts(s)
    if m is None:
        return None
    zs = [a.GetAtomicNum() for a in m.GetAtoms()]
    return zs if all(z > 0 for z in zs) else None


for _name, _geom in list(CANONICAL_FG_GEOMETRIES.items()):
    _z = _fg_atomic_numbers(_name)
    if _z is not None and len(_z) == len(_geom):
        FG_ELEMENTS[_name] = _z


def get_fg_elements(fg_name: str) -> List[int]:
    """Atomic numbers of a functional group's template atoms (canonical order). [] if unknown."""
    return list(FG_ELEMENTS.get(fg_name, []))
