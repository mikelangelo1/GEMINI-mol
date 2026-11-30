"""SE(3)-equivariant graph transformer (genuinely equivariant).

Earlier this module's ``SE3EfficientTransformer`` was *not* equivariant: it modulated
each x/y/z axis of the relative position by an independent scalar, added a wrong-signed
distance bias to attention, and emitted vectors through a fixed-frame ``Linear(H, 3)``
(see ARCHITECTURE_AUDIT.md). It has been rewritten so equivariance holds by
construction and is verifiable (tests/test_se3_transformer.py).

Each node carries invariant scalar features ``s`` [B, S, H] and equivariant vector
features ``v`` [B, S, H, 3]. Scalar features are updated by multi-head attention with a
learned radial (distance) bias — all invariant. Vector features are updated only
through equivariant operations: attention-weighted neighbour vectors, invariant-scalar
× (equivariant) unit relative-position, and equivariant channel mixing / gating
(PaiNN-style). The output exposes invariant ``scalar_features`` and an equivariant
per-atom ``vector_features`` [B, S, 3] used as the diffusion noise direction.

The public interface is unchanged:
    SE3EfficientTransformer(hidden_size, num_layers, num_heads, enable_geometric, node_input_size)
    forward(x[B,S,F or H], positions[B,S,3], edge_index=None, mask[B,S]) ->
        {'scalar_features': [B,S,H], 'vector_features': [B,S,3]}
"""
import math
from typing import Optional, Dict

import torch
import torch.nn as nn

Tensor = torch.Tensor


class _GaussianRBF(nn.Module):
    def __init__(self, num_rbf: int, cutoff: float):
        super().__init__()
        offset = torch.linspace(0.0, cutoff, num_rbf)
        self.register_buffer("offset", offset)
        self.coeff = -0.5 / ((offset[1] - offset[0]).item() ** 2)

    def forward(self, dist):  # [..., 1] -> [..., num_rbf]
        return torch.exp(self.coeff * (dist - self.offset) ** 2)


class _EquivariantVectorNorm(nn.Module):
    """Equivariant RMS normalisation of vector features [B, S, H, 3].

    Divides by an *invariant* scalar (the RMS of the per-channel vector norms),
    which preserves direction (hence rotation equivariance) while bounding the
    scale, then applies a learnable per-channel gain. Without this the vector
    residual stream is unnormalised and the PaiNN gating reads ‖v‖/‖v‖² back into
    the updates — a runaway loop that exploded ‖v‖ to ~1e6 and corrupted the model
    (see feature-norm audit). Vectors cannot be mean-centred without breaking
    equivariance, so this is scale-only (no mean subtraction), like TorchMD-Net.
    """

    def __init__(self, hidden: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, v):  # [B, S, H, 3] -> [B, S, H, 3]
        n2 = (v ** 2).sum(-1)                              # [B,S,H] invariant per-channel
        rms = torch.sqrt(n2.mean(-1, keepdim=True) + self.eps)  # [B,S,1] invariant
        return (v / rms.unsqueeze(-1)) * self.weight.view(1, 1, -1, 1)


class _EquivariantTransformerLayer(nn.Module):
    """One dense equivariant transformer block over a (masked) complete graph.

    Pre-norm on every read of the residual streams: scalars via LayerNorm, vectors
    via an equivariant RMS norm. All vector-derived quantities (neighbour mix,
    U/V projections, the dot-product and ‖Vv‖ that gate the scalar update) are
    computed from the *normalised* vector, so the gating can no longer amplify an
    already-large ‖v‖. This is what keeps training stable past the point the
    un-normalised version diverged.
    """

    def __init__(self, hidden: int, num_heads: int, num_rbf: int, cutoff: float,
                 dropout: float = 0.0):
        super().__init__()
        assert hidden % num_heads == 0
        self.h = hidden
        self.heads = num_heads
        self.hd = hidden // num_heads
        self.cutoff = cutoff

        # Dropout on the INVARIANT scalar updates only (never on vectors — that would
        # break equivariance). This regularises training AND, run in .train() mode at
        # inference, provides the stochasticity MC-dropout epistemic uncertainty needs
        # (the scalar perturbations propagate to the vector/coord prediction via the
        # gates). Previously the denoiser had no dropout, so epistemic ≈ 0.
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hidden)          # scalar prenorm (attention sublayer)
        self.ln2 = nn.LayerNorm(hidden)         # scalar prenorm (vector/gate sublayer)
        self.vnorm = _EquivariantVectorNorm(hidden)  # equivariant vector prenorm
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.val = nn.Linear(hidden, hidden)
        # LayerNorm the RBF edge features before they project to attention scores / gate.
        # With a wide receptive field the RBF sees many long-range, low-density activations;
        # normalising prevents wide-range distances from dominating or flattening the softmax
        # (and stabilises the attention-score variance against the structural covariate shift
        # when the pocket context widens). [stability guard for wide-radius graphs]
        self.rbf_ln = nn.LayerNorm(num_rbf)
        self.rbf_bias = nn.Linear(num_rbf, num_heads)
        # Learned per-edge weight gate (TargetDiff e_w = sigmoid(MLP(dist)), per-head here):
        # multiplies the post-softmax attention so each edge's contribution is bounded to
        # [0,1]. With KNN over a 32-neighbour / 10A receptive field, the un-gated aggregation
        # grew unbounded and exploded the scalar/type stream (type loss ->34). The gate caps
        # the aggregated context at <= max|value|, which is the stabiliser the gate-less KNN
        # version was missing. Invariant (function of invariant RBF distances).
        self.edge_gate = nn.Linear(num_rbf, num_heads)
        self.o_s = nn.Linear(hidden, hidden)

        # vector update
        self.vec_neigh = nn.Linear(hidden, hidden, bias=False)   # channel mix of neighbour vectors
        self.relpos_gate = nn.Linear(hidden, hidden)             # invariant per-channel gate
        self.U = nn.Linear(hidden, hidden, bias=False)
        self.V = nn.Linear(hidden, hidden, bias=False)
        self.upd = nn.Linear(2 * hidden, 3 * hidden)
        # EGNN-style LOCALISED coordinate-update head (Route 2 — sharper geometry). A learned
        # per-edge scalar over the invariant distance (RBF) features weights the relative-
        # position UNIT vectors, which are then SUMMED over local neighbours:
        #     dx_i = sum_{j in N(i)} (x_i - x_j)/||x_i-x_j|| * phi(rbf_ij)
        # This is a force-like, strictly local update (the EGNN / TargetDiff geometric
        # inductive bias) that sharpens bond lengths — vs the prior PaiNN-vector head, where
        # the coordinate delta came from the smoothing softmax-mean attention vector stream
        # (dense all-to-all attention blurs the local potential-energy surface -> the 0.22A
        # bond-std plateau). Equivariant: a sum of (invariant scalar) x (equivariant relative
        # vector). ZERO-INITIALISED output -> identity start (no coordinate motion until the
        # model learns it; the stabiliser that prevents the deep-refinement explosion).
        self.coord_edge = nn.Sequential(nn.Linear(num_rbf, hidden), nn.SiLU(),
                                        nn.Linear(hidden, 1))
        nn.init.zeros_(self.coord_edge[-1].weight)
        nn.init.zeros_(self.coord_edge[-1].bias)
        # PaiNN-vector coordinate head (the GLOBAL-SCALE anchor). The EGNN edge head ALONE
        # collapsed generation (NN stuck ~0.5A over 3 epochs): a pure pairwise force with an
        # unconstrained learned magnitude has no equilibrium, so over the 1000-step reverse
        # process w learned net-attractive and pulled atoms together. The PaiNN head reads the
        # vector stream v (trained directly against the coordinate MSE -> the CORRECT bond-length
        # scale, NN 1.38 / bond-std 0.22). So we KEEP it as the scale anchor and ADD the EGNN
        # term as a local sharpening correction (both zero-init -> identity start).
        self.x_out = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.x_out.weight)

    def forward(self, s, v, rel_unit, rbf, cutoff_w, pair_mask, node_mask):
        B, S, H = s.shape
        sn = self.ln(s)
        q = self.q(sn).view(B, S, self.heads, self.hd)
        k = self.k(sn).view(B, S, self.heads, self.hd)
        val = self.val(sn).view(B, S, self.heads, self.hd)

        # attention logits [B, heads, S, S] (invariant)
        rbf_n = self.rbf_ln(rbf)                                     # stabilise edge features
        score = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(self.hd)
        bias = (self.rbf_bias(rbf_n) * cutoff_w).permute(0, 3, 1, 2)   # [B,heads,S,S]
        score = score + bias
        score = score.masked_fill(~pair_mask.unsqueeze(1), float("-inf"))
        a = torch.softmax(score, dim=-1)                            # over j
        a = torch.nan_to_num(a)                                     # rows fully masked -> 0
        # Learned per-edge gate (sigmoid in [0,1]) on the post-softmax weights: bounds each
        # edge's contribution so sum_j a_ij*e_ij <= 1, keeping the aggregated context bounded
        # (the missing piece that let the gate-less KNN aggregation explode the type stream).
        ew = torch.sigmoid(self.edge_gate(rbf_n)).permute(0, 3, 1, 2)  # [B,heads,S,S]
        a = a * ew

        # ---- scalar update (invariant) ----
        ctx = torch.einsum("bhij,bjhd->bihd", a, val).reshape(B, S, H)
        s = s + self.drop(self.o_s(ctx))

        # ---- vector update (equivariant), all reads from NORMALISED streams ----
        sn2 = self.ln2(s)
        vn = self.vnorm(v)
        a_mean = a.mean(1)                                          # [B,S,S] head-averaged weights
        # (1) attention-weighted neighbour vectors (from normalised v)
        neigh = torch.einsum("bij,bjhd->bihd", a_mean, vn.reshape(B, S, self.heads, self.hd * 3))
        neigh = neigh.reshape(B, S, H, 3)
        # (2) invariant-scalar x unit relative position (per head, broadcast to channels)
        relpos_head = torch.einsum("bhij,bijc->bihc", a, rel_unit)  # [B,S,heads,3]
        relpos = relpos_head.repeat_interleave(self.hd, dim=2)      # [B,S,H,3]
        relpos = self.relpos_gate(sn2).unsqueeze(-1) * relpos       # invariant gate * equivariant
        v = v + self.vec_neigh(neigh.transpose(2, 3)).transpose(2, 3) + relpos

        # ---- PaiNN-style gated update (equivariant), gate from normalised v ----
        vn = self.vnorm(v)
        Uv = self.U(vn.transpose(2, 3)).transpose(2, 3)            # [B,S,H,3]
        Vv = self.V(vn.transpose(2, 3)).transpose(2, 3)
        Vv_norm = torch.sqrt((Vv ** 2).sum(-1) + 1e-8)            # [B,S,H] invariant, bounded
        gate = self.upd(torch.cat([sn2, Vv_norm], dim=-1))
        g_ss, g_sv, g_vv = torch.split(gate, self.h, dim=-1)
        dot = (Uv * Vv).sum(-1)                                    # [B,S,H] invariant, bounded
        s = s + self.drop(g_ss + g_sv * dot)
        v = v + g_vv.unsqueeze(-1) * Uv

        v = v * node_mask.unsqueeze(-1).unsqueeze(-1).to(v.dtype)   # zero padded nodes

        # ---- coordinate update = PaiNN scale anchor + EGNN local sharpening ----
        # (1) PaiNN-vector head: a learned projection of the vector stream to one 3-vector per
        # node. The vector stream is trained against the coordinate MSE, so this carries the
        # CORRECT global bond-length scale (NN 1.38). Zero-init -> identity start.
        dx = self.x_out(self.vnorm(v).transpose(2, 3)).squeeze(-1)  # [B,S,3] equivariant
        # (2) EGNN-style LOCALISED force-like correction: sum of neighbour relative vectors
        # weighted by a learned distance gate -> sharpens bond lengths. ADDED (not replacing)
        # so it cannot own the global scale (EGNN-alone collapsed to NN~0.5 with no equilibrium).
        w = self.coord_edge(rbf).squeeze(-1)                        # [B,S,S] invariant edge weight
                                                                    # (RAW rbf: preserve absolute
                                                                    # distance magnitude for force scale)
        w = w * cutoff_w.squeeze(-1)                                # smooth local distance envelope
        w = w.masked_fill(~pair_mask, 0.0)                          # strictly local neighbours
        dx = dx + torch.einsum("bij,bijc->bic", w, rel_unit)       # [B,S,3] equivariant
        dx = dx * node_mask.unsqueeze(-1).to(dx.dtype)
        return s, v, dx


class SE3EfficientTransformer(nn.Module):
    """SE(3)-equivariant transformer with geometric (vector) features."""

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        enable_geometric: bool = True,
        node_input_size: int = None,
        num_rbf: int = 32,
        cutoff: float = 5.0,
        knn: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.enable_geometric = enable_geometric
        self.cutoff = cutoff
        self.knn = knn

        self.input_projection = (
            nn.Linear(node_input_size, hidden_size)
            if node_input_size is not None and node_input_size != hidden_size else None
        )
        self.rbf = _GaussianRBF(num_rbf, cutoff)
        self.layers = nn.ModuleList([
            _EquivariantTransformerLayer(hidden_size, num_heads, num_rbf, cutoff, dropout)
            for _ in range(num_layers)
        ])
        self.scalar_out = nn.LayerNorm(hidden_size)
        self.vnorm_out = _EquivariantVectorNorm(hidden_size)      # bound vector scale before readout
        self.vector_out = nn.Linear(hidden_size, 1, bias=False)   # equivariant channel contraction

    def forward(self, x: Tensor, positions: Optional[Tensor] = None,
                edge_index: Optional[Tensor] = None,
                mask: Optional[Tensor] = None,
                keep: Optional[Tensor] = None,
                movable: Optional[Tensor] = None) -> Dict[str, Tensor]:
        """``keep`` [B,S] (bool): if given, nodes with keep=False may not be ATTENDED
        TO (used for classifier-free conditioning dropout — hides the protein pocket
        from the ligand so the model learns the unconditional distribution). They are
        still valid output nodes (node_mask), only invisible as attention targets."""
        if x.dim() != 3:
            raise ValueError(f"Expected [batch, seq, feat], got {x.shape}")
        B, S, _ = x.shape
        if self.input_projection is not None:
            x = self.input_projection(x)
        s = x
        v = torch.zeros(B, S, self.hidden_size, 3, device=x.device, dtype=x.dtype)

        if mask is None:
            mask = torch.ones(B, S, dtype=torch.bool, device=x.device)
        node_mask = mask.bool()
        keep_j = keep.bool() if keep is not None else None

        def _geom(pos):
            rel = pos.unsqueeze(2) - pos.unsqueeze(1)                  # [B,S,S,3]
            d = rel.norm(dim=-1, keepdim=True)
            ru = rel / (d + 1e-8)
            dd = d.squeeze(-1)                                          # [B,S,S]
            # RADIUS graph at self.cutoff (=10A): each node attends to all VALID neighbours
            # within the cutoff. The wider 10A field (vs the prior 5A) captures pocket-ligand
            # binding interactions and non-local ring-closure pairs. The denser neighbourhood
            # is made stable by RBF-LN on the edge features (dampens backward gradient fan-in)
            # + the type-head LayerNorm (absorbs the scalar covariate shift) + the learned
            # edge-weight gate. KNN was tried and repeatedly diverged on our dense-attention
            # backbone; radius + these guards is the stable wide-field design.
            within = dd < self.cutoff
            pm = node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & within
            if keep_j is not None:                                    # CFG: hide pocket as attn target
                pm = pm & keep_j.unsqueeze(1)
            dc = d.clamp(max=self.cutoff)
            cw = 0.5 * (torch.cos(math.pi * dc / self.cutoff) + 1.0)
            return ru, self.rbf(d), cw, pm

        if positions is None or not self.enable_geometric:
            # no geometry: scalar-only transformer (vectors stay zero, no coord refinement)
            pair_mask = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
            if keep_j is not None:
                pair_mask = pair_mask & keep_j.unsqueeze(1)
            zdist = torch.zeros(B, S, S, 1, device=x.device, dtype=x.dtype)
            rel_unit = torch.zeros(B, S, S, 3, device=x.device, dtype=x.dtype)
            rbf = self.rbf(zdist)
            cutoff_w = (0.5 * (torch.cos(math.pi * zdist / self.cutoff) + 1.0)
                        * (zdist < self.cutoff).float())
            for layer in self.layers:
                s, v, _ = layer(s, v, rel_unit, rbf, cutoff_w, pair_mask, node_mask)
            vec = self.vector_out(self.vnorm_out(v).transpose(2, 3)).squeeze(-1)
            return {"scalar_features": self.scalar_out(s) * node_mask.unsqueeze(-1),
                    "vector_features": vec * node_mask.unsqueeze(-1)}

        # ---- ITERATIVE coordinate refinement (EGNN-style; Satorras et al. 2021) ----
        # Each layer recomputes the geometry from the UPDATED positions and predicts an
        # equivariant per-node displacement; ligand atoms move, protein stays fixed
        # context. This lets the backbone progressively SHARPEN geometry instead of
        # predicting one displacement from a frozen input frame (the cause of our blurry
        # bond lengths vs DDPM SBDD baselines). The output vector is the total displacement
        # Δ = x0_pred - x_t, consumed by the trainer as pred_x0 = x_t + Δ.
        if positions.dim() == 2:
            positions = positions.unsqueeze(0)
        x_work = positions.clone()
        move = (movable.bool() if movable is not None else node_mask).unsqueeze(-1)
        for layer in self.layers:
            rel_unit, rbf, cutoff_w, pair_mask = _geom(x_work)
            s, v, dx = layer(s, v, rel_unit, rbf, cutoff_w, pair_mask, node_mask)
            x_work = x_work + dx * move.to(x_work.dtype)              # protein (move=0) stays fixed
        vec = (x_work - positions) * node_mask.unsqueeze(-1).to(x_work.dtype)
        return {"scalar_features": self.scalar_out(s) * node_mask.unsqueeze(-1),
                "vector_features": vec}
