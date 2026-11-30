"""Protein-ligand clash-repulsion guidance for reverse diffusion.

Root-cause finding (2026-07-19): the model's low docking scores are NOT bad molecules — they are
protein-CLASHING poses. 8% of generated ligand atoms overlap the protein (<2.2A) vs 0.4% for
TargetDiff, giving Vina_Score +8.6 (positive = clash) while the same molecules dock to -5.9 once
pushed out of the clash. The only relaxation in the pipeline is ligand-only MMFF (protein-unaware),
so nothing ever resolves the overlap, and training has no excluded-volume term.

This applies a soft, analytic van-der-Waals repulsion between generated ligand atoms and the (fixed)
pocket atoms during the last denoising steps, so poses are emitted clash-free and land in the correct
binding basin instead of the deep-clash basin that local optimisation cannot escape. Unlike the
affinity gradient (which failed — accurate ranking is not a usable coordinate gradient), a repulsive
overlap force is geometrically well-posed and correct by construction.

Frames: sampling runs in the NORMALISED binding-centred frame x_t; world = x_t*SCALE + center. The
force is computed in world Angstroms then mapped back (÷SCALE) and ADDED to the predicted clean x0
(same units / convention as AffinityGuidance).
"""
import torch
from ..diffusion import LIGAND_COORD_SCALE


class ClashGuidance:
    def __init__(self, prot_pos_world, center, scale=0.5, r0=3.4, pocket_r=12.0,
                 max_push=2.0, tmax_frac=0.6, num_timesteps=1000, device="cuda"):
        """
        prot_pos_world : [P,3] protein world-Angstrom coords (fixed).
        center         : [3] binding center (world Angstroms) = target.center.
        scale          : strength of the per-step push added to predicted x0 (normalised frame).
        r0             : target minimum heavy-heavy protein-ligand distance (A); overlap when d<r0.
        pocket_r       : cap protein atoms within this radius (A) of each ligand centroid.
        max_push       : clamp per-atom world-Angstrom push per step (stability).
        tmax_frac      : only guide when t/T <= tmax_frac (structure formed; skip pure-noise steps).
        """
        self.P = prot_pos_world.to(device).float()
        self.center = center.to(device).float()
        self.scale, self.r0, self.pocket_r = scale, r0, pocket_r
        self.max_push, self.tmax_frac = max_push, tmax_frac
        self.T = num_timesteps
        self.device = device
        self.n_applied = 0
        self.last_clash = None   # exposed for logging

    @torch.no_grad()
    def gradient(self, x_t_lig, lig_z, batch_lig, t_frac):
        """x_t_lig [Nlig,3] normalised ligand coords; batch_lig [Nlig] molecule id; t_frac=t/T.
        Returns a per-atom delta to ADD to the predicted x0 (normalised frame) that pushes ligand
        atoms out of protein overlap, or None outside the guidance window."""
        if t_frac > self.tmax_frac:
            return None
        x_world = x_t_lig.detach() * LIGAND_COORD_SCALE + self.center   # [N,3] world A
        delta = torch.zeros_like(x_world)
        P = self.P
        B = int(batch_lig.max().item()) + 1
        n_clash = 0
        for m in range(B):
            sel = batch_lig == m
            L = x_world[sel]                                            # [nl,3]
            if L.numel() == 0:
                continue
            cen = L.mean(0)
            keep = (P - cen).norm(dim=-1) < self.pocket_r
            if keep.sum() == 0:
                continue
            Pk = P[keep]                                               # [np,3]
            diff = L[:, None, :] - Pk[None, :, :]                      # [nl,np,3]
            d = diff.norm(dim=-1).clamp(min=1e-3)                      # [nl,np]
            overlap = (self.r0 - d).clamp(min=0)                       # [nl,np] >0 where clashing
            n_clash += int((d.min(dim=1).values < 2.2).sum().item())
            u = diff / d[..., None]                                    # unit protein->ligand
            push = (overlap[..., None] * u).sum(1)                     # [nl,3] world A, away from protein
            delta[sel] = push
        # clamp per-atom magnitude for stability, map world -> normalised, apply strength
        norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        delta = delta * (norm.clamp(max=self.max_push) / norm)
        self.last_clash = n_clash
        return self.scale * delta / LIGAND_COORD_SCALE
