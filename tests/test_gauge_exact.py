"""gauge_exact=True: symmetric bandwidth on the distances, one global weight on
the drift term, so Sinkhorn balancing absorbs gradient drifts exactly."""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from flowsne import EntropicRandersAffinity  # noqa: E402

DT = torch.float64


def _data(n=150, d=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=DT)
    X[: n // 3] *= 0.3  # uneven density: the per-row bandwidths differ a lot
    return X


def _drifts(X):
    d = X.shape[1]
    J = torch.zeros(d, d, dtype=DT)
    for k in range(0, d, 2):
        J[k, k + 1], J[k + 1, k] = -1.0, 1.0
    H = torch.diag(torch.tensor([1.0, -1.0] * (d // 2), dtype=DT))
    return dict(uniform=torch.eye(d, dtype=DT)[0].expand_as(X), quadratic=X @ H, rotation=X @ J.T)


def _tv(P, Q):
    return 0.5 * (P - Q).abs().sum().item()


def test_no_drift_balanced_is_symmetric():
    X = _data()
    P = EntropicRandersAffinity(gauge_exact=True)(X)
    assert _tv(P, P.T) < 1e-7
    assert _tv(*(lambda Q: (Q, Q.T))(EntropicRandersAffinity()(X))) > 0.05  # default: it is not


@pytest.mark.parametrize("power", [1.0, 2.0])
def test_balanced_is_blind_to_gradients_only(power):
    X = _data()
    P0 = EntropicRandersAffinity(gauge_exact=True, cost_power=power)(X)
    for name, V in _drifts(X).items():
        P = EntropicRandersAffinity(gauge_exact=True, cost_power=power, omega=V)(X)
        P_default = EntropicRandersAffinity(cost_power=power, omega=V)(X)
        if name == "rotation":
            assert _tv(P, P0) > 0.05
        else:
            assert _tv(P, P0) < 1e-7
            assert _tv(P_default, EntropicRandersAffinity(cost_power=power)(X)) > 0.02


def test_potential_mode_any_potential():
    X = _data()
    psi = 0.3 * torch.sin(3 * X[:, 0]) + 0.2 * X[:, 1] ** 3
    kw = dict(gauge_exact=True, drift_mode="potential")
    assert _tv(EntropicRandersAffinity(omega=psi, **kw)(X), EntropicRandersAffinity(**kw)(X)) < 1e-7


def test_row_stochastic_gradient_is_target_reweighting():
    X = _data()
    n = X.shape[0]
    psi = 0.3 * X[:, 0]
    kw = dict(gauge_exact=True, drift_mode="potential", doubly_stochastic=False)
    aff = EntropicRandersAffinity(omega=psi, **kw)
    P = aff(X)
    W = EntropicRandersAffinity(**kw)(X) * torch.exp(aff.drift_weight_ * psi)[None, :]
    assert torch.allclose(P, W / W.sum(1, keepdim=True) / n, atol=1e-12)


def test_sign_convention_and_float32():
    X = _data(d=2)
    V = _drifts(X)["rotation"]
    P = EntropicRandersAffinity(gauge_exact=True, omega=V)(X)
    n = X.shape[0]
    offset = n * (P @ X) - X
    assert (offset * V).sum() > 0  # mass moves WITH the given velocity
    P32 = EntropicRandersAffinity(gauge_exact=True, omega=V.float())(X.float())
    assert _tv(P32.double(), P) < 1e-3


def test_drift_gain():
    X = _data()
    V = _drifts(X)
    P0 = EntropicRandersAffinity(gauge_exact=True)(X)
    tv = [_tv(EntropicRandersAffinity(gauge_exact=True, drift_gain=g, omega=V["rotation"])(X), P0) for g in (0.0, 1.0, 2.0)]
    assert tv[0] < 1e-9 and tv[0] < tv[1] < tv[2]
    assert _tv(EntropicRandersAffinity(gauge_exact=True, drift_gain=3.0, omega=V["quadratic"])(X), P0) < 1e-7
    with pytest.raises(ValueError):
        EntropicRandersAffinity(drift_gain=2.0)


def test_unsupported_combinations():
    for kw in (dict(sparsity=True), dict(doubly_stochastic="split"), dict(drift_mode="frozen")):
        with pytest.raises(NotImplementedError):
            EntropicRandersAffinity(gauge_exact=True, **kw)
