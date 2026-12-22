"""Dense float32 joint fits: the Randers cost of close points far from the
origin must keep |drift| <= rho |dz|, and its gradient must match float64."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from flowsne import RandersAffinity, randers_distance  # noqa: E402
from flowsne.distances import drift_term  # noqa: E402


def _layout(n=300, d=2):
    g = torch.Generator().manual_seed(0)
    Z = 25 * torch.randn(n, d, generator=g, dtype=torch.float64)
    Z[1::2] = Z[::2] + 3e-3 * torch.randn(n // 2, d, generator=g, dtype=torch.float64)  # close pairs
    w = torch.randn(n, d, generator=g, dtype=torch.float64)
    return Z, 0.9 * w / w.norm(dim=1, keepdim=True)


def _grad(Z, w, dtype):
    Z = Z.clone().to(dtype).requires_grad_()
    d = randers_distance(Z, w.to(dtype))
    off = ~torch.eye(len(Z), dtype=torch.bool)
    torch.logsumexp(-torch.log1p(d[off] ** 2), 0).backward()
    return Z.grad.double()


@pytest.mark.parametrize("d", [2, 10])
def test_float32_gradient_matches_float64(d):
    Z, w = _layout(d=d)
    G = _grad(Z, w, torch.float64)
    assert (_grad(Z, w, torch.float32) - G).norm() < 1e-3 * G.norm()


def test_float32_cost_stays_admissible():
    Z, w = _layout()
    Z, w = Z.float(), w.float()
    off = ~torch.eye(len(Z), dtype=torch.bool)
    ratio = randers_distance(Z, w)[off] / randers_distance(Z, torch.zeros_like(w))[off]
    assert ratio.min() > 0.099 and ratio.max() < 1.901


@pytest.mark.parametrize("mode", ["averaged", "frozen", "potential"])
def test_low_and_high_dimensional_formulas_agree(mode):
    Z, w = _layout(d=16)
    if mode == "potential":
        w = 0.1 * Z[:, 0]
    pad = torch.zeros(len(Z), 1, dtype=Z.dtype)       # 17 columns: the matrix-product branch
    wide = w if mode == "potential" else torch.cat([w, pad], 1)
    assert torch.allclose(randers_distance(Z, w, mode=mode),
                          randers_distance(torch.cat([Z, pad], 1), wide, mode=mode), atol=1e-6)
    d = randers_distance(Z, w, mode=mode) - randers_distance(Z, w * 0, mode=mode)
    ok = randers_distance(Z, w, mode=mode) > 0
    assert torch.allclose(d[ok], drift_term(Z, w, mode=mode)[ok], atol=1e-6)


def test_loss_gradient_through_the_flow():
    Z, _ = _layout()
    n = len(Z)
    P = torch.full((n, n), 1.0 / (n * (n - 1)), dtype=torch.float64).fill_diagonal_(0)
    out = []
    for dt in (torch.float64, torch.float32):
        torch.manual_seed(0)
        aff = RandersAffinity(2)
        with torch.no_grad():
            for q in aff.parameters():
                q.add_(0.3 * torch.randn(q.shape))
        aff = aff.to(dt)
        Zt = Z.clone().to(dt).requires_grad_()
        aff.cross_entropy(Zt, P.to(dt)).backward()
        out.append(Zt.grad.double())
    assert (out[1] - out[0]).norm() < 1e-3 * out[0].norm()
