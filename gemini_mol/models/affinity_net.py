"""SE(3)-invariant, differentiable affinity predictor (Stage-3 keystone).

Predicts gnina CNNaffinity (pKd) from a protein-pocket + ligand pose. SE(3)-invariant (messages use
only pairwise distances) and differentiable w.r.t. ligand coordinates, so ∇_x affinity flows to the
ligand atoms — the guidance signal. Trained as a deep ensemble (see AffinityEnsemble) for epistemic
uncertainty. Design: docs/affinity_net_design.md.
"""
import torch
import torch.nn as nn
from torch_scatter import scatter_mean, scatter_sum
from torch_cluster import radius_graph


class GaussianRBF(nn.Module):
    def __init__(self, num_rbf: int = 20, cutoff: float = 5.0):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, cutoff, num_rbf))
        self.gamma = (num_rbf / cutoff) ** 2

    def forward(self, d: torch.Tensor) -> torch.Tensor:      # d [E] -> [E, num_rbf]
        return torch.exp(-self.gamma * (d.unsqueeze(-1) - self.centers) ** 2)


class EGNNInvLayer(nn.Module):
    """Invariant EGNN/SchNet message-passing layer: node scalars updated from distance-RBF messages;
    NO coordinate update (this is a scalar predictor). Distances are differentiable in x."""
    def __init__(self, hidden: int, num_rbf: int):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden + num_rbf, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.gate = nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid())
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, rbf, edge_index, n_nodes):
        i, j = edge_index                                     # messages j -> i
        m = self.edge_mlp(torch.cat([h[i], h[j], rbf], dim=-1))
        m = m * self.gate(m)
        agg = scatter_mean(m, i, dim=0, dim_size=n_nodes)     # O(1)-scale aggregation
        h = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        return self.norm(h)


class AffinityNet(nn.Module):
    """Single SE(3)-invariant affinity predictor. forward returns pKd per complex [B]."""
    def __init__(self, num_elements: int = 100, hidden: int = 128, num_layers: int = 5,
                 num_rbf: int = 20, cutoff: float = 5.0):
        super().__init__()
        self.cutoff = cutoff
        self.elem_embed = nn.Embedding(num_elements, hidden)
        self.flag_embed = nn.Embedding(2, hidden)             # 0=protein, 1=ligand
        self.rbf = GaussianRBF(num_rbf, cutoff)
        self.layers = nn.ModuleList([EGNNInvLayer(hidden, num_rbf) for _ in range(num_layers)])
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1))

    def forward(self, z, flag, pos, lig_mask, batch):
        """z [N] atomic numbers, flag [N] 0/1, pos [N,3] (ligand rows require grad for guidance),
        lig_mask [N] bool, batch [N] graph id. Returns [B] predicted pKd."""
        n = z.size(0)
        h = self.elem_embed(z.clamp(max=self.elem_embed.num_embeddings - 1)) + self.flag_embed(flag)
        # radius graph in the current pose; distances (differentiable) feed the RBF messages.
        edge_index = radius_graph(pos, r=self.cutoff, batch=batch, loop=False, max_num_neighbors=32)
        d = (pos[edge_index[0]] - pos[edge_index[1]]).norm(dim=-1)
        rbf = self.rbf(d)
        for layer in self.layers:
            h = layer(h, rbf, edge_index, n)
        # pool LIGAND atoms per graph (they've seen the pocket via protein-ligand edges)
        B = int(batch.max().item()) + 1
        hl = h[lig_mask]; bl = batch[lig_mask]
        graph = torch.cat([scatter_sum(hl, bl, dim=0, dim_size=B),
                           scatter_mean(hl, bl, dim=0, dim_size=B)], dim=-1)
        return self.readout(graph).squeeze(-1)


class AffinityEnsemble(nn.Module):
    """Deep ensemble of AffinityNets. predict() returns (mean, epistemic_var). The mean's gradient
    w.r.t. ligand pos is the guidance signal; the variance is the decision-relevant uncertainty."""
    def __init__(self, m: int = 5, **kw):
        super().__init__()
        self.members = nn.ModuleList([AffinityNet(**kw) for _ in range(m)])

    def forward(self, *a, **k):                               # mean prediction (for training a member call member directly)
        preds = torch.stack([net(*a, **k) for net in self.members], 0)
        return preds.mean(0)

    @torch.no_grad()
    def predict(self, *a, **k):
        preds = torch.stack([net(*a, **k) for net in self.members], 0)   # [M,B]
        return preds.mean(0), preds.var(0)

    def mean_with_grad(self, *a, **k):
        """Differentiable ensemble mean (for computing ∇_x affinity during guidance)."""
        return torch.stack([net(*a, **k) for net in self.members], 0).mean(0)
