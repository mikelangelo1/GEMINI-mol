"""Forward diffusion for the fragment-frame targets (STEP 2).

Three modalities, each with a clean q(x_t | x_0) and a terminal prior:
  - positions (fragment centers + linker atoms): VP Gaussian on the SAME sigmoid schedule the
    coord model uses -> x_t = sqrt(abar) x0 + sqrt(1-abar) eps ; prior N(0, I).
  - orientations (fragment frames): IGSO(3) (isotropic Gaussian on SO(3)); prior = uniform SO(3).
  - types (fragment type / linker element): uniform categorical diffusion; prior = uniform.

Positions are handled in the LIGAND_COORD_SCALE-normalised, pocket-centred frame (as the coord
model), so the Gaussian prior is calibrated. The IGSO(3) noise level is tied to the same schedule
(sigma_t grows from ~0 to ~uniform as t: T). This module only implements the FORWARD process +
priors; the reverse (model) is step 3.
"""
from __future__ import annotations
import numpy as np

try:
    import torch as _torch
except Exception:  # torch optional for the pure-numpy forward/gate paths
    _torch = None

# ---- schedule (matches configs/train-coord-*.yaml: sigmoid, beta 1e-7..1e-2, T=1000) ----

def sigmoid_alpha_bars(T: int = 1000, beta_start: float = 1e-7, beta_end: float = 1e-2) -> np.ndarray:
    x = np.linspace(-6, 6, T)
    s = 1.0 / (1.0 + np.exp(-x))
    betas = beta_start + (beta_end - beta_start) * s
    return np.cumprod(1.0 - betas)


# ---- IGSO(3): isotropic Gaussian on SO(3) ----------------------------------------------------

def _igso3_angle_density(omega: np.ndarray, eps: float, L: int = 500) -> np.ndarray:
    """Unnormalised marginal density of the rotation ANGLE omega in (0, pi] under IGSO(3) with
    variance parameter eps (= sigma^2). Includes the Haar factor (1-cos omega)/pi."""
    l = np.arange(L)[None, :]                      # [1, L]
    w = omega[:, None]                             # [W, 1]
    series = ((2 * l + 1) * np.exp(-l * (l + 1) * eps)
              * np.sin((l + 0.5) * w) / np.sin(w / 2.0)).sum(axis=1)
    return (1.0 - np.cos(omega)) / np.pi * series


def sample_igso3_angles(eps: float, n: int, n_grid: int = 2048) -> np.ndarray:
    """Sample n rotation angles from IGSO(3)(eps) via inverse-CDF over a fine grid on (0, pi]."""
    grid = np.linspace(1e-4, np.pi, n_grid)
    pdf = np.clip(_igso3_angle_density(grid, eps), 0, None)
    cdf = np.cumsum(pdf); cdf /= cdf[-1]
    u = np.random.rand(n)
    return np.interp(u, cdf, grid)


def sample_igso3(eps: float, n: int) -> np.ndarray:
    """Sample n rotation VECTORS (axis-angle) from IGSO(3)(eps): uniform axis * IGSO3 angle."""
    ang = sample_igso3_angles(eps, n)
    axis = np.random.randn(n, 3)
    axis /= (np.linalg.norm(axis, axis=1, keepdims=True) + 1e-12)
    return axis * ang[:, None]


def rotvec_to_matrix(v: np.ndarray) -> np.ndarray:
    """Rodrigues on a batch [n,3] -> [n,3,3] (standard axis-angle, NOT the negated lib convention)."""
    v = np.asarray(v, dtype=float)
    if v.ndim == 1:
        v = v[None, :]
    th = np.linalg.norm(v, axis=1, keepdims=True)               # [n,1]
    k = v / (th + 1e-12)
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1] = -k[:, 2]; K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2];  K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]; K[:, 2, 1] = k[:, 0]
    th = th[:, :, None]
    return np.eye(3)[None] + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def sample_uniform_so3(n: int) -> np.ndarray:
    """n uniform rotation matrices (via a random quaternion)."""
    q = np.random.randn(n, 4); q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((n, 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


class FragmentForwardDiffusion:
    def __init__(self, T: int = 1000, beta_start: float = 1e-7, beta_end: float = 1e-2,
                 igso3_eps_min: float = 0.01, igso3_eps_max: float = 2.5):
        self.T = T
        self.abar = sigmoid_alpha_bars(T, beta_start, beta_end)          # [T]
        # IGSO(3) variance schedule tied to the same clock. Use (1-abar) (NOT sqrt(1-abar)) so
        # orientation scrambles at roughly the same pace positions lose signal (sqrt(1-abar)
        # saturated orientation by t~250 while positions stay concentrated to t~700 — an
        # imbalance that makes the SO(3) target near-uniform for most of the schedule).
        frac = 1.0 - self.abar                                           # 0 -> ~1, tracks pos SNR
        self.igso3_eps = igso3_eps_min + (igso3_eps_max - igso3_eps_min) * frac

    # positions: x0 [.,3] normalised frame ------------------------------------------------------
    def q_pos(self, x0: np.ndarray, t: int, noise: np.ndarray = None):
        a = self.abar[t]
        if noise is None:
            noise = np.random.randn(*x0.shape)
        return np.sqrt(a) * x0 + np.sqrt(1.0 - a) * noise

    # orientations: R0 [.,3,3] ------------------------------------------------------------------
    def q_rot(self, R0: np.ndarray, t: int):
        R0 = np.asarray(R0, dtype=float)
        if R0.ndim == 2:
            R0 = R0[None]
        noise = rotvec_to_matrix(sample_igso3(float(self.igso3_eps[t]), len(R0)))
        return noise @ R0                       # left-multiply: rotate frame by IGSO3 noise

    # types: categorical uniform diffusion ------------------------------------------------------
    def q_type(self, type0: np.ndarray, t: int, num_classes: int):
        """Each label stays with prob abar_t, else resampled uniformly (uniform/multinomial diffusion)."""
        a = self.abar[t]
        type0 = np.asarray(type0)
        keep = np.random.rand(len(type0)) < a
        rand = np.random.randint(0, num_classes, size=len(type0))
        return np.where(keep, type0, rand)

    # priors ------------------------------------------------------------------------------------
    def prior_pos(self, n): return np.random.randn(n, 3)
    def prior_rot(self, n): return sample_uniform_so3(n)
    def prior_type(self, n, num_classes): return np.random.randint(0, num_classes, size=n)

    # ---- ATOM-LEVEL forward noising (step 3) --------------------------------------------------
    def noise_atom_level(self, clean_pos: np.ndarray, atom_owner: np.ndarray, t: int,
                         noise: np.ndarray = None):
        """Forward-noise a molecule at ATOM level with rigid fragments (the atom-level design).

        clean_pos [N,3] in the normalised frame; atom_owner [N] = fragment id (>=0) or -1 (linker).
        Linker atoms diffuse independently (VP Gaussian). Each fragment is noised as a RIGID BODY:
        its centroid diffuses (VP Gaussian) and the whole cluster is rotated by an IGSO(3) sample
        about that centroid — so intra-fragment geometry (the aromatic ring) is preserved exactly
        at every t. The model's x0 target is `clean_pos` (unchanged); only the input is noised.
        Returns noised_pos [N,3]."""
        clean_pos = np.asarray(clean_pos, dtype=float)
        owner = np.asarray(atom_owner)
        out = clean_pos.copy()
        a = self.abar[t]
        eps = float(self.igso3_eps[t])
        # linker atoms
        lm = owner < 0
        if lm.any():
            nz = np.random.randn(int(lm.sum()), 3) if noise is None else noise[lm]
            out[lm] = np.sqrt(a) * clean_pos[lm] + np.sqrt(1.0 - a) * nz
        # fragments (rigid)
        for fi in np.unique(owner[owner >= 0]):
            idx = np.where(owner == fi)[0]
            centroid = clean_pos[idx].mean(0)
            c_noise = np.random.randn(3)
            noised_centroid = np.sqrt(a) * centroid + np.sqrt(1.0 - a) * c_noise
            Rn = rotvec_to_matrix(sample_igso3(eps, 1))[0]
            out[idx] = noised_centroid[None, :] + (clean_pos[idx] - centroid) @ Rn.T
        return out

    def noise_ligand_fragments_torch(self, x0, owner, t: int):
        """Torch, single-molecule: rigid-noise ligand atoms for training. x0 [N,3] torch (normalised),
        owner [N] long (>=0 fragment id, -1 linker), t scalar. Fragment atoms move rigidly (centroid
        VP-Gaussian + IGSO(3) rotation), linker atoms independent Gaussian. IGSO(3)/Rodrigues sampled
        in numpy (few fragments/mol) and moved to the tensor's device/dtype."""
        assert _torch is not None
        a = float(self.abar[t]); eps = float(self.igso3_eps[t])
        xt = x0.clone()
        lm = owner < 0
        if bool(lm.any()):
            xt[lm] = a ** 0.5 * x0[lm] + (1 - a) ** 0.5 * _torch.randn_like(x0[lm])
        for fid in _torch.unique(owner[owner >= 0]).tolist():
            idx = (owner == fid).nonzero(as_tuple=True)[0]
            centroid = x0[idx].mean(0)
            cn = a ** 0.5 * centroid + (1 - a) ** 0.5 * _torch.randn(3, device=x0.device, dtype=x0.dtype)
            Rn = _torch.as_tensor(rotvec_to_matrix(sample_igso3(eps, 1))[0], device=x0.device, dtype=x0.dtype)
            xt[idx] = cn.unsqueeze(0) + (x0[idx] - centroid) @ Rn.T
        return xt
