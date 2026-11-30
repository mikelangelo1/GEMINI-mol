# SE(3) Affinity Net — design notes

**Purpose.** A coordinate-based, SE(3)-**invariant**, **differentiable** predictor of binding affinity
(gnina CNNaffinity / pKd) from a protein-pocket + ligand pose, trained as a **deep ensemble** so it
emits a point prediction *and* epistemic uncertainty. It is the student that turns the gnina teacher
into (a) an in-loop affinity **gradient** for guidance and (b) an **uncertainty** signal for gating —
the two things that make the binding + uncertainty contributions real.

The uncertainty it emits is attached to the quantity that matters here, binding affinity, which is
also where this model is weakest against published baselines, and it is decision-relevant: the
gradient guides generation while the uncertainty gates, ranks and risk-modulates candidates.

## Inputs / output
- Ligand: `x_L ∈ R^{N_L×3}` (the differentiable target), elements `z_L`. From the generator's pose.
- Protein pocket: `x_P`, `z_P`, capped to atoms within **10 Å** of the ligand centroid (matches gnina's
  local grid; keeps the graph small). Fixed (not differentiated).
- Node input features: `Embed(element)` ⊕ `flag(protein/ligand)` → `h⁰ ∈ R^{N×H}`.
- Output: scalar `ŷ` = predicted CNNaffinity (pKd). Regression.

## Architecture (SE(3)-invariant EGNN, mirrors `models/branches/egnn_backbone.py`)
Reuse the message structure that's already validated in the repo; disable coordinate updates so the
net is a pure invariant scalar predictor (SchNet/EGNN-invariant):

```
h = Embed(z) ⊕ flag                                   # [N,H]
edges: pairs within cutoff 5 Å (P-P, P-L, L-L); L-L incl. bonds
for L in 1..K (K≈4–6):
    d_ij   = ||x_i - x_j||                             # invariant, differentiable in x_L
    rbf_ij = GaussianRBF(d_ij)                         # [.,num_rbf]
    m_ij   = φ_e(h_i, h_j, rbf_ij) * gate(·)           # edge message (existing edge_mlp+gate)
    h_i    = h_i + φ_h(h_i, mean_j m_ij)               # node update; NO coordinate update
    h      = LayerNorm(h)
z_graph = pool_{i∈ligand}(h_i)          # sum + mean over LIGAND atoms (perm-invariant)
ŷ       = MLP(z_graph)                   # → scalar pKd
```
- **Invariance**: only pairwise distances enter → output invariant to global rotation/translation. ✓
- **Differentiability**: `d_ij` is differentiable in `x_L` → `∇_{x_L} ŷ` flows to ligand atoms → the
  guidance gradient. ✓ (protein coords detached)
- **Pooling over ligand atoms** (not protein): affinity is a property of the ligand-in-pocket; pooling
  ligand nodes (which have seen the pocket via P-L edges) is the right readout and keeps it O(N_L).
- Size: H=128, K=5, ~few hundred K params/model. Small; trains in minutes–hours on the 5070 Ti.

## Ensemble uncertainty
- **Deep ensemble** of M=5 nets, independent init + data-shuffle seeds.
- Inference: `ŷ = mean_m ŷ_m` (prediction); `u = var_m ŷ_m` (epistemic uncertainty).
- Optional aleatoric: each net also predicts `σ_m` via a Gaussian-NLL head → total `u = var(μ) + mean(σ²)`.
  Start with deep-ensemble variance only (this is the decision-relevant epistemic signal we validated
  the whole approach on); add NLL head if calibration needs it.

## Training
- **Data**: `data/affinity_labels/*.pkl` — (tid, ligand pose, cnn_affinity, cnn_score, source). Protein
  looked up from LMDB by tid. Real + jittered poses give the affinity landscape (real ~6.1, jitter → ~2.3).
- **Split by POCKET** (held-out pockets for val) — never split poses of the same pocket across train/val
  (leakage). Test pockets (the 100 benchmark pockets) strictly excluded.
- **Loss**: Huber on normalized pKd; optionally weight each label by `cnn_score` (trust confident gnina
  poses more). Normalize pKd to zero-mean/unit-var (store stats for de-norm).
- **Augment**: random global rotation/translation (regularizes; net is invariant so cheap) + small extra
  coord jitter beyond the label jitter.
- **Validate**: Pearson/Spearman of predicted vs gnina CNNaffinity on held-out pockets. **Bar: r ≳ 0.6**
  to be useful for ranking; also sanity-check the gradient (moving a ligand atom into a clash should
  *lower* predicted affinity).

## Integration
1. **Ranking / gating**: score each generated mol's `(ŷ, u)`; keep confident-high-affinity (e.g. high
   `ŷ`, low `u`); dock only survivors with real gnina/Vina (uncertainty-directed compute).
2. **Risk-aware guidance** (during reverse diffusion, LOW–MID t only, where structure is formed):
   `x_L ← x_L + λ · ∇_{x_L} ŷ / (1 + β·u)` — push toward better binding, gently where the net is
   uncertain/OOD. (Do NOT guide at high t: pose is pure noise, gradient meaningless.)
3. **Conformal wrapper** (guarantee): calibrate `u` on held-out pockets → prediction intervals; enables
   "generate under a guaranteed affinity threshold."

## Risks / notes
- Net must be robust to imperfect poses (why we train on jitter). If val-r on jittered poses is low, add
  model-generated poses (generate on TRAINING pockets, score with gnina) to match the deployment
  distribution — bigger label run, deferred unless needed.
- Guidance is only as good as the net; if r < ~0.5, use the net for *ranking/gating* only (still lifts
  the reported metrics via selection + resampling) and rely on gnina for the final truth.
- Fairness for a #1 claim: report generate-then-select at matched budget, and lean on
  guidance/resampling that *improves* molecules, not pure filtering (see [[uncertainty-redesign]]).
```
