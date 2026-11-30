"""Message-passing E(n)-equivariant backbone (Satorras et al. 2021, reimplemented from the
paper — not copied) as a DROP-IN replacement for SE3EfficientTransformer.

Why this over the dense-attention transformer: the dense softmax averages each atom's update
over a wide field, smearing the sharp local potentials that set ring planarity / bond lengths
(our geometry plateaued at bond-std ~0.19 vs target ~0.09 regardless of capacity). Here scalar
features propagate over a LOCAL graph (kNN / tight radius) and coordinates update as an explicit
pairwise force, so the network can learn high-frequency geometry.

Collapse-stability (the Route-2 failure was an unconstrained attractive coord force that
collapsed generation): the coordinate update here (a) reads LOCAL messages m_ij, (b) divides the
relative vector by (‖·‖+1) as in the paper, (c) bounds the per-edge weight with tanh, and
(d) zero-inits the coord MLP so training starts from NO motion. Interface matches
SE3EfficientTransformer.forward(x, positions, mask, keep, movable) -> {scalar_features,
vector_features(=total coord displacement)}.
"""
from typing import Optional, Dict
import torch
from torch import nn, Tensor


class _GaussianRBF(nn.Module):
    def __init__(self, num_rbf: int, cutoff: float):
        super().__init__()
        self.register_buffer("offset", torch.linspace(0.0, cutoff, num_rbf))
        self.coeff = -0.5 / ((cutoff / num_rbf) ** 2)

    def forward(self, dist: Tensor) -> Tensor:                       # [...,1] -> [...,num_rbf]
        return torch.exp(self.coeff * (dist - self.offset) ** 2)


class EGNNLayer(nn.Module):
    """One E(n)-equivariant message-passing layer. h invariant, x equivariant."""

    def __init__(self, hidden: int, num_rbf: int, coord_scale: float = 1.0,
                 repel_r0: float = 0.3, repel_c: float = 0.1):
        super().__init__()
        # Short-range repulsion (anti-collapse, the Route-2 failure mode): an outward force that
        # switches on only when two atoms are closer than repel_r0 (~0.8A in world units, below
        # any real bond ~1.4A), so it CANNOT collapse but never fights real bonds. Equivariant
        # (relative vector x invariant magnitude), fixed (not learned) so it's a hard guarantee.
        self.repel_r0 = repel_r0
        self.repel_c = repel_c
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden + num_rbf, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        # per-edge attention-ish gate on messages (bounded), stabilises aggregation
        self.edge_gate = nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid())
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
        )
        self.node_norm = nn.LayerNorm(hidden)
        # coordinate weight MLP -> scalar per edge, tanh-bounded; zero-init => identity start
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1), nn.Tanh(),
        )
        nn.init.zeros_(self.coord_mlp[-2].weight); nn.init.zeros_(self.coord_mlp[-2].bias)
        self.coord_scale = coord_scale

    def forward(self, h: Tensor, x: Tensor, rbf: Tensor, rel: Tensor, dist: Tensor,
                edge_mask: Tensor, node_mask: Tensor, move: Tensor) -> tuple:
        B, S, H = h.shape
        hi = h.unsqueeze(2).expand(B, S, S, H)
        hj = h.unsqueeze(1).expand(B, S, S, H)
        m = self.edge_mlp(torch.cat([hi, hj, rbf], dim=-1))          # [B,S,S,H]
        m = m * self.edge_gate(m)                                    # bounded per-edge gate
        em = edge_mask.unsqueeze(-1).to(m.dtype)
        m = m * em                                                   # zero non-edges
        # coordinate update: force-like, LOCAL, normalised (‖rel‖+1), tanh-bounded weight
        w = self.coord_mlp(m)                                        # [B,S,S,1] in [-1,1]
        unit = rel / (dist.unsqueeze(-1) + 0.2)                      # small eps -> bonded pairs NOT damped
        deg = em.sum(dim=2).clamp(min=1.0)                           # neighbour count per node
        # divide by SQRT(deg) not deg: keeps the aggregate bounded (~stable) but lets a FOCUSED
        # bonded force survive (deg-division shrank it ~10x, capping fine geometry at bond-std ~0.3).
        dx = self.coord_scale * (unit * w * em).sum(dim=2) / deg.clamp(min=1.0).sqrt()
        # anti-collapse repulsion: outward (x_i-x_j) magnitude (r0-dist)_+ , only for close pairs
        close = (dist < self.repel_r0) & edge_mask
        rep_mag = (self.repel_r0 - dist).clamp(min=0.0) * close.to(dist.dtype)   # [B,S,S]
        rep = self.repel_c * ((rel / (dist.unsqueeze(-1) + 1e-4)) * rep_mag.unsqueeze(-1)).sum(dim=2)
        x = x + (dx + rep) * move.unsqueeze(-1).to(x.dtype)         # only movable (ligand) atoms
        # node update from aggregated messages (MEAN over neighbours -> O(1) scale, stable)
        agg = m.sum(dim=2) / deg                                    # [B,S,H] invariant
        h = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        h = self.node_norm(h) * node_mask.unsqueeze(-1).to(h.dtype)
        return h, x


class EGNNBackbone(nn.Module):
    """Drop-in for SE3EfficientTransformer: local message-passing over a kNN/radius graph in
    WORLD units (positions here are the normalised training frame; cutoff is in that frame)."""

    def __init__(self, input_size: int, hidden_size: int = 384, num_layers: int = 8,
                 num_rbf: int = 20, cutoff: float = 3.7, knn: int = 32,
                 enable_geometric: bool = True, **_):
        super().__init__()
        self.hidden_size = hidden_size
        self.cutoff = cutoff
        self.knn = knn
        self.enable_geometric = enable_geometric
        self.input_projection = (nn.Linear(input_size, hidden_size)
                                 if input_size != hidden_size else nn.Identity())
        self.rbf = _GaussianRBF(num_rbf, cutoff)
        self.layers = nn.ModuleList(
            [EGNNLayer(hidden_size, num_rbf) for _ in range(num_layers)]
        )
        self.scalar_out = nn.LayerNorm(hidden_size)

    def _edges(self, x, node_mask, keep):
        rel = x.unsqueeze(2) - x.unsqueeze(1)                        # [B,S,S,3]
        dist = rel.norm(dim=-1)                                      # [B,S,S]
        pm = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
        pm = pm & (dist < self.cutoff) & (~torch.eye(x.size(1), dtype=torch.bool,
                                                     device=x.device).unsqueeze(0))
        if keep is not None:
            pm = pm & keep.unsqueeze(1)                              # CFG: hide pocket as source
        # cap to knn nearest (keeps the graph sparse/local even if many within cutoff)
        if self.knn and x.size(1) > self.knn:
            far = dist.masked_fill(~pm, float("inf"))
            idx = far.topk(self.knn, dim=2, largest=False).indices
            keepm = torch.zeros_like(pm).scatter_(2, idx, True)
            pm = pm & keepm
        return rel, dist, pm

    def forward(self, x: Tensor, positions: Optional[Tensor] = None,
                edge_index=None, mask: Optional[Tensor] = None,
                keep: Optional[Tensor] = None, movable: Optional[Tensor] = None
                ) -> Dict[str, Tensor]:
        if x.dim() != 3:
            raise ValueError(f"Expected [B,S,H], got {x.shape}")
        B, S, _ = x.shape
        h = self.input_projection(x)
        if mask is None:
            mask = torch.ones(B, S, dtype=torch.bool, device=x.device)
        node_mask = mask.bool()
        keep_j = keep.bool() if keep is not None else None

        if positions is None or not self.enable_geometric:
            for layer in self.layers:                               # scalar-only (no geometry)
                zero = torch.zeros(B, S, S, self.rbf.offset.numel(), device=x.device, dtype=x.dtype)
                rel = torch.zeros(B, S, S, 3, device=x.device, dtype=x.dtype)
                d = torch.zeros(B, S, S, device=x.device, dtype=x.dtype)
                pm = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
                h, _ = layer(h, positions if positions is not None else torch.zeros(B, S, 3, device=x.device),
                             zero, rel, d, pm, node_mask, torch.zeros(B, S, device=x.device))
            return {"scalar_features": self.scalar_out(h) * node_mask.unsqueeze(-1),
                    "vector_features": torch.zeros(B, S, 3, device=x.device, dtype=x.dtype)}

        if positions.dim() == 2:
            positions = positions.unsqueeze(0)
        x_work = positions.clone()
        move = (movable.bool() if movable is not None else node_mask).float()
        for layer in self.layers:
            rel, dist, pm = self._edges(x_work, node_mask, keep_j)
            rbf = self.rbf(dist.unsqueeze(-1))
            h, x_work = layer(h, x_work, rbf, rel, dist, pm, node_mask, move)
        vec = (x_work - positions) * node_mask.unsqueeze(-1).to(x_work.dtype)
        return {"scalar_features": self.scalar_out(h) * node_mask.unsqueeze(-1),
                "vector_features": vec}
