"""Uncertainty-corrected affinity guidance (Path C core).

Turns the differentiable SE(3) affinity ensemble into an in-loop guidance signal for reverse
diffusion: at each retained step it computes the gradient of predicted binding affinity (gnina
CNNaffinity, pKd) w.r.t. the ligand coordinates and RISK-WEIGHTS it by the ensemble's epistemic
variance — so the generator is pushed toward stronger binding where the surrogate is confident and
barely nudged where it is uncertain/OOD (exactly the failure mode we measured: net is OOD on
generated molecules but its variance flags it, corr 0.78).

Frames: sampling runs in the NORMALISED, binding-centred frame x_t; the affinity net was trained on
TRUE-ANGSTROM world coords with ATOMIC NUMBERS. So we map x_lig_world = x_t*SCALE + center, use the
pocket's raw atomic numbers + world coords, autograd back to x_t (chain rule carries SCALE), and add
the result to the predicted clean coordinates (eps_guided, x0-parameterised) — same normalised units.
"""
import torch
from ..diffusion import LIGAND_COORD_SCALE


class AffinityGuidance:
    def __init__(self, ensemble, prot_z, prot_pos_world, center, meta,
                 scale=1.0, beta=1.0, pocket_r=10.0, tmax_frac=0.6, num_timesteps=1000, device="cuda"):
        """
        ensemble       : list of trained AffinityNet members (differentiable).
        prot_z         : [P] protein atomic numbers (long).
        prot_pos_world : [P,3] protein world-Angstrom coords.
        center         : [3] binding center (world Angstroms) = target.center.
        meta           : {ymean, ystd} label normalisation (predictions are in normalised space).
        scale          : lambda — guidance strength (added to predicted x0 in normalised frame).
        beta           : risk-weight strength; effective grad = grad / (1 + beta*var).
        pocket_r       : keep protein atoms within this radius (A) of each ligand centroid.
        tmax_frac      : only guide when t/T <= tmax_frac (structure formed; skip pure-noise steps).
        """
        self.nets = ensemble
        self.prot_z = prot_z.to(device)
        self.prot_pos = prot_pos_world.to(device).float()
        self.center = center.to(device).float()
        self.ymean, self.ystd = meta["ymean"], meta["ystd"]
        self.scale, self.beta, self.pocket_r, self.tmax_frac = scale, beta, pocket_r, tmax_frac
        self.T = num_timesteps
        self.device = device
        self.last_var = None   # exposed for logging / gating
        self.n_applied = 0

    def _affinity_mean_var(self, x_lig_world, lig_z, batch_lig):
        """Build per-molecule complexes (pocket capped around each ligand) and return (mean[B],
        var[B]) predicted affinity. Differentiable in x_lig_world."""
        B = int(batch_lig.max().item()) + 1
        zs, flags, poss, batches = [], [], [], []
        P = self.prot_pos
        for m in range(B):
            sel = batch_lig == m
            lw = x_lig_world[sel]                                   # [nl,3] (grad)
            lz = lig_z[sel]
            cen = lw.mean(0).detach()
            keep = (P - cen).norm(dim=-1) < self.pocket_r
            if keep.sum() < 4:
                keep = (P - cen).norm(dim=-1).argsort()[:32]        # fallback: nearest 32
                pk, pzk = P[keep], self.prot_z[keep]
            else:
                pk, pzk = P[keep], self.prot_z[keep]
            pos = torch.cat([pk, lw], 0)
            z = torch.cat([pzk, lz], 0)
            flag = torch.cat([torch.zeros(pk.size(0), dtype=torch.long, device=self.device),
                              torch.ones(lw.size(0), dtype=torch.long, device=self.device)])
            zs.append(z); flags.append(flag); poss.append(pos)
            batches.append(torch.full((pos.size(0),), m, dtype=torch.long, device=self.device))
        z = torch.cat(zs); flag = torch.cat(flags); pos = torch.cat(poss); batch = torch.cat(batches)
        lig_mask = flag.bool()
        preds = torch.stack([n(z, flag, pos, lig_mask, batch) for n in self.nets], 0)  # [M,B] normalised
        return preds.mean(0), preds.var(0)

    def gradient(self, x_t_lig, lig_z, batch_lig, t_frac):
        """x_t_lig [Nlig,3] normalised ligand coords; lig_z [Nlig] atomic numbers; batch_lig [Nlig]
        molecule id; t_frac = t/T. Returns per-atom guidance delta to ADD to the predicted x0
        (normalised frame), risk-weighted, or None outside the guidance window."""
        if t_frac > self.tmax_frac:
            return None
        # sampling runs under torch.no_grad(); force-enable grad so the affinity forward builds a
        # graph and we can backprop to the ligand coordinates.
        with torch.enable_grad():
            x = x_t_lig.detach().requires_grad_(True)
            x_world = x * LIGAND_COORD_SCALE + self.center             # normalised -> world (grad)
            mean, var = self._affinity_mean_var(x_world, lig_z, batch_lig)
            # maximise affinity -> ascend mean; sum over molecules for a single backward
            grad = torch.autograd.grad(mean.sum(), x)[0]               # d aff / d x_t
        self.last_var = var.detach()
        # risk weight: per-molecule 1/(1+beta*var), broadcast to that molecule's atoms
        w = 1.0 / (1.0 + self.beta * var.detach().clamp(min=0))         # [B]
        w_atom = w[batch_lig].unsqueeze(-1)                             # [Nlig,1]
        return self.scale * grad * w_atom
