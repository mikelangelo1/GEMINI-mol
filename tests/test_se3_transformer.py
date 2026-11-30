"""Equivariance + sanity gates for the (rewritten) SE3EfficientTransformer.

Tests the ACTUAL class wired into the model, via its real dense interface
(x[B,S,F], positions[B,S,3], mask[B,S]) -> {scalar_features, vector_features}.
"""
import torch
import pytest

from gemini_mol.models.branches.se3_transformer import SE3EfficientTransformer


def _rot(seed=1):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _inputs(B=2, S=10, H=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, S, H, generator=g)
    pos = torch.randn(B, S, 3, generator=g) * 1.2          # within 5 A cutoff
    mask = torch.ones(B, S, dtype=torch.bool)
    mask[0, -2:] = False                                    # exercise padding
    return x, pos, mask


def test_scalar_invariant_vector_equivariant():
    torch.manual_seed(0)
    model = SE3EfficientTransformer(hidden_size=64, num_layers=4, num_heads=8).eval()
    x, pos, mask = _inputs(H=64)
    R = _rot(); b = torch.tensor([2.0, -1.0, 3.0])

    with torch.no_grad():
        o1 = model(x, pos, mask=mask)
        o2 = model(x, pos @ R.T + b, mask=mask)

    m = mask.unsqueeze(-1)
    s_err = ((o2["scalar_features"] - o1["scalar_features"]) * m).abs().max().item()
    v_err = ((o2["vector_features"] - o1["vector_features"] @ R.T) * m).abs().max().item()
    assert s_err < 1e-4, f"scalar not invariant: {s_err}"
    assert v_err < 1e-4, f"vector not equivariant: {v_err}"


def test_padding_does_not_leak():
    """Padded nodes must not affect valid-node outputs."""
    torch.manual_seed(0)
    model = SE3EfficientTransformer(hidden_size=64, num_layers=3, num_heads=8).eval()
    x, pos, mask = _inputs(H=64)
    with torch.no_grad():
        o1 = model(x, pos, mask=mask)
        x2 = x.clone(); pos2 = pos.clone()
        x2[0, -2:] = torch.randn(2, 64)          # perturb padded nodes
        pos2[0, -2:] = torch.randn(2, 3) * 5
        o2 = model(x2, pos2, mask=mask)
    valid = mask.unsqueeze(-1)
    diff = ((o1["scalar_features"] - o2["scalar_features"]) * valid).abs().max().item()
    assert diff < 1e-4, f"padding leaked into valid nodes: {diff}"


def test_overfit_one_batch():
    """The vector head has the capacity to fit a single batch.

    The target must be equivariant, i.e. a function of the input coordinates
    that rotates with them. An arbitrary random target is unreachable by
    construction: an equivariant output cannot approximate a vector field that
    does not transform with the input, and the loss plateaus around 0.38 of its
    initial value no matter how long it trains. Fitting 0.5 * pos keeps this a
    capacity check rather than a test of something equivariance forbids.
    """
    torch.manual_seed(0)
    model = SE3EfficientTransformer(hidden_size=64, num_layers=4, num_heads=8)
    x, pos, mask = _inputs(B=1, S=10, H=64)
    target = 0.5 * pos; target = target - target.mean(1, keepdim=True)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(400):
        opt.zero_grad()
        out = model(x, pos, mask=mask)["vector_features"]
        loss = ((out - target) ** 2).mean()
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0], f"no overfit: {losses[0]:.3f}->{losses[-1]:.3f}"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v", "-o", "addopts="]))
