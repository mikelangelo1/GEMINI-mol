"""End-to-end construction + equivariance harness for the GeminiMol model.

Validates the ACTUAL model (encoders -> SE3 transformer -> outputs) on a synthetic
protein+ligand batch: the predicted coordinate noise (se3_vector_features) must be
rotation-equivariant on ligand atoms and the scalar features invariant. This is the
gate for the GeminiMol refactor — run before and after to catch regressions.

Encoders that need extra structural inputs (FG frames, sidechain, torsion) are
disabled here to match the production training config and keep the batch minimal.
"""
import torch
import pytest
from torch_geometric.data import Data, Batch

from gemini_mol.models.se3_gnn_model import GeminiMol


def _build_model():
    return GeminiMol(
        hidden_size=64, num_layers=3, num_heads=8, embedding_dim=32,
        enable_uncertainty=True, enable_consistency_loss=False,
        use_protein_sidechain=False, use_protein_torsion=False,
        use_ligand_fg=False, use_ligand_fg_frames=False, use_ligand_scaffolds=False,
    ).eval()


def _complex(n_prot=20, n_lig=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    # Match the data pipeline: batch.x holds protein AA indices [0,20] and ligand
    # ELEMENT indices [0,7] (not FG indices). ProteinLigandEmbedding applies both
    # embedding tables to all indices before masking, so indices must be < min vocab.
    prot_x = torch.randint(0, 21, (n_prot,), generator=g)
    lig_x = torch.randint(0, 8, (n_lig,), generator=g)
    x = torch.cat([prot_x, lig_x])
    pos = torch.randn(n_prot + n_lig, 3, generator=g) * 2.0
    lig_flag = torch.cat([torch.zeros(n_prot, dtype=torch.bool),
                          torch.ones(n_lig, dtype=torch.bool)])
    return Data(x=x, pos=pos, lig_flag=lig_flag)


def _rot(seed=1):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_model_constructs_and_forwards():
    model = _build_model()
    batch = Batch.from_data_list([_complex(seed=1), _complex(seed=2)])
    t = torch.randint(0, 1000, (batch.x.size(0),))
    out = model(batch, timesteps=t)
    assert "se3_vector_features" in out
    assert out["se3_vector_features"].shape == (batch.x.size(0), 3)


def test_end_to_end_equivariance():
    model = _build_model()
    base = [_complex(seed=1), _complex(seed=2)]
    batch = Batch.from_data_list([d.clone() for d in base])
    t = torch.zeros(batch.x.size(0), dtype=torch.long)  # fixed t for determinism
    lig = batch.lig_flag

    R = _rot()
    rot = [d.clone() for d in base]
    for d in rot:
        d.pos = d.pos @ R.T
    batch_r = Batch.from_data_list(rot)

    with torch.no_grad():
        o1 = model(batch, timesteps=t)
        o2 = model(batch_r, timesteps=t)

    v1, v2 = o1["se3_vector_features"], o2["se3_vector_features"]
    s1, s2 = o1["se3_features"], o2["se3_features"]
    lm = lig.unsqueeze(-1)
    v_err = ((v2 - v1 @ R.T) * lm).abs().max().item()
    s_err = (s2 - s1).abs().max().item()
    assert v_err < 1e-3, f"coord-noise not equivariant end-to-end: {v_err}"
    assert s_err < 1e-3, f"scalar features not invariant end-to-end: {s_err}"


def test_continuous_type_input_and_heads():
    """De-novo type-diffusion path: continuous (noisy one-hot) ligand types in,
    13-class clean-type logits out; coord-noise stays equivariant; bond logits
    work. The model predicts clean-type logits for the categorical diffusion
    objective, not Gaussian noise over a continuous one-hot."""
    model = _build_model()
    K = GeminiMol.NUM_ATOM_TYPES
    assert K == 13, f"expected 13 add_aromatic atom types, got {K}"

    base = [_complex(seed=1), _complex(seed=2)]
    batch = Batch.from_data_list([d.clone() for d in base])
    N = batch.x.size(0)
    g = torch.Generator().manual_seed(3)
    batch.ligand_type_t = torch.randn(N, K, generator=g)   # continuous noisy types
    t = torch.zeros(N, dtype=torch.long)
    lig = batch.lig_flag

    out = model(batch, timesteps=t)
    assert out["type_logits"].shape == (N, K)
    assert out["se3_vector_features"].shape == (N, 3)

    # equivariance still holds with the continuous-type input
    R = _rot()
    rot = [d.clone() for d in base]
    for d in rot:
        d.pos = d.pos @ R.T
    batch_r = Batch.from_data_list(rot)
    batch_r.ligand_type_t = batch.ligand_type_t
    with torch.no_grad():
        o1 = model(batch, timesteps=t)
        o2 = model(batch_r, timesteps=t)
    v_err = ((o2["se3_vector_features"] - o1["se3_vector_features"] @ R.T)
             * lig.unsqueeze(-1)).abs().max().item()
    assert v_err < 1e-3, f"coord-noise not equivariant with type input: {v_err}"

    # bond head: ligand-only pairwise logits, symmetric, 5 classes
    sl = o1["se3_features"][lig]
    xl = batch.pos[lig]
    bl = model.bond_logits(sl, xl)
    M = int(lig.sum())
    assert bl.shape == (M, M, GeminiMol.NUM_BOND_TYPES)
    assert (bl - bl.transpose(0, 1)).abs().max().item() < 1e-5


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v", "-o", "addopts="]))
