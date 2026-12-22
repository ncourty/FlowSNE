"""TorchDR-compatible affinities built on the closed-form Randers distance
approximations in ``distances.py``.

Two classes, matching a self-referential-entropic-OT dimensionality
reduction pipeline's two halves:

- ``EntropicRandersAffinity`` (input side): a self-referential entropic
  affinity over the DATA space, with an asymmetric Randers ground cost
  built from a given per-point drift (e.g. RNA velocity) -- the direct
  Finsler generalisation of TorchDR's own entropic-affinity /
  ``SinkhornAffinity`` constructions, following ``torchdr.affinity.base
  .LogAffinity``'s calling convention exactly.
- ``RandersAffinity`` (output/embedding side): an asymmetric Student-t-like
  kernel over the EMBEDDING space, with the same Randers ground cost, now
  driven by a pluggable ``flow`` network (``flowsne.flows``) instead of a
  fixed drift -- fit jointly with the embedding coordinates via
  ``flowsne.embedding.JointAffinityMatcher``.

Both support ``drift_mode="frozen"`` or ``"averaged"`` (``distances.py``),
the only two Randers-distance approximations this project uses -- no
graph/heat-kernel diffusion proxy.
"""

from __future__ import annotations

import math
import warnings
from typing import Literal, Optional, Tuple, Union

import torch
import torch.nn as nn

from torchdr.affinity.base import LogAffinity
from torchdr.affinity.entropic import NormalizedStudentAffinity
from torchdr.utils import to_torch

from .distances import (
    DriftMode, bounded_direction, drift_term, randers_distance, randers_distance_indexed,
    randers_distance_lazy, randers_distance_pairs, randers_knn, rescale_admissible,
)
from .flows import mlp_flow, potential_flow, scalar_flow


def _segment_logsumexp(values: torch.Tensor, segments: torch.Tensor, n: int) -> torch.Tensor:
    """``out[s] = logsumexp(values[segments == s])`` for s in range(n)."""
    m = values.new_full((n,), -math.inf).scatter_reduce(
        0, segments, values, reduce="amax", include_self=True)
    s = values.new_zeros(n).scatter_add(0, segments, torch.exp(values - m[segments]))
    return m + s.log()
from .flows import mlp_flow


# ===========================================================================
# Input-side: self-referential entropic affinity with a Randers ground cost
# ===========================================================================

class EntropicRandersAffinity(LogAffinity):
    r"""Self-referential entropic affinity over the data space, with an
    asymmetric Randers ground cost tilted by a given per-point drift
    ``omega`` (e.g. RNA velocity): the Finsler generalisation of a plain
    entropic/SNE affinity.

    Construction, per row ``i``: a per-point bandwidth ``tau_i`` is
    calibrated (by bisection) so the row distribution
    ``p_{j|i} = softmax_j(-d_F(x_i->x_j)^2 / tau_i)`` has the target
    perplexity (the standard t-SNE-style calibration, generalised to an
    asymmetric cost) -- self-transport (``j=i``) is always excluded. If
    ``doubly_stochastic=True`` (default), the resulting kernel is then
    Sinkhorn-balanced to uniform marginals :math:`a=b=\tfrac1n\mathbf1`,
    matching SNEkhorn's own construction (this is what fixes the
    heterogeneous-density / hub problem a plain row-normalised affinity
    does not address); ``doubly_stochastic=False`` skips that step (a
    cheaper, un-regularised alternative -- useful as an ablation to isolate
    how much of any downstream effect comes from the asymmetric ground cost
    alone versus from marginal control, not a recommended default).

    Both modes return an affinity with the SAME overall scale convention
    (entries summing to 1 over the whole matrix, uniform ~1/n row/column
    sums), so either is a drop-in ``affinity_in`` for an embedding fit.

    Parameters
    ----------
    perplexity : float or "auto", optional
        Target perplexity for the per-row bandwidth calibration. "auto"
        (default) uses ``sqrt(n)`` -- a scale-adaptive default that avoids
        the failure mode of a FIXED target (e.g. a fixed neighbour count)
        becoming an ever-shrinking fraction of the dataset as ``n`` grows.
    drift_mode : {"frozen", "averaged", "potential"}, optional
        Which closed-form Randers distance approximation to use (see
        ``distances.py``). Default "averaged" (one order more accurate,
        same cost). "potential": the drift is a gradient, ``omega`` is then
        a FORWARD potential psi (shape (n,), higher = later), and the cost is
        the exact ``||x_j - x_i|| - (psi_j - psi_i)`` -- see ``omega_scale``.
    cost_power : float, optional
        The ground cost is ``d_F ** cost_power``. Default 2 (SNE's squared
        distance). With 1 and ``drift_mode="potential"``, the row-stochastic
        affinity is EXACTLY the symmetric one with each row's targets
        reweighted by ``exp(psi_j / tau_i)`` (the ``-psi_i`` term cancels in
        the row normalisation, per-row bandwidths included); with 2 it does
        not factorise.
    max_omega_norm : float, optional
        The given drift is globally rescaled (preserving relative
        magnitude across points) so its largest norm equals this value,
        enforcing the Randers admissibility bound ``||omega|| < 1``.
        Default 0.95.
    omega_scale : float, optional
        Use ``omega_scale * omega`` as is instead of rescaling by this
        call's own maximum -- for a sequence of affinities that must share
        one scale (e.g. snapshots over time, where the drift's magnitude
        changes and that change should stay visible). Every scaled norm
        must then be below ``max_omega_norm`` (checked). Default None.
        With ``drift_mode="potential"`` there is no automatic rescaling (a
        potential's admissibility, 1-Lipschitz, is a property of pairs, not
        of points): ``omega_scale * psi`` is used as given (default scale 1),
        and making it 1-Lipschitz over the pairs that matter is the caller's
        job; inadmissible pairs get distance 0 (clamped).
    doubly_stochastic : bool or "split", optional
        Sinkhorn-balance to uniform marginals (default True) or leave as a
        plain row-stochastic softmax (False). See above. ``"split"``
        normalises the two parts of the cost separately: with
        ``S = (C + C^T)/2`` and ``A = (C - C^T)/2`` (``C`` = the directed
        cost, power included), the bandwidth is calibrated and Sinkhorn
        balancing run on ``S`` alone, giving column potentials ``g``; the
        affinity is then the row softmax of ``g_j - C_ij / tau_i``, i.e.
        the balanced symmetric affinity tilted row-stochastically by
        ``exp(-A_ij / tau_i)``. With no drift it is the balanced affinity;
        with a drift, the density/hub term of the row-stochastic affinity
        is gone (balanced away on ``S``) but, unlike full balancing, the
        gradient part of the drift is not absorbed by the potentials.
        Dense only; rows sum to 1/n, columns do not.
    gauge_exact : bool, optional
        Build the kernel from the two parts of the Randers cost separately,
        ``log K_ij = -||dx||^p / sqrt(tau_i tau_j) - c A_ij`` (``p`` =
        ``cost_power``, ``A`` the antisymmetric drift term), instead of
        ``-d_F^p / tau_i``. Raising ``d_F`` to a power and dividing row ``i``
        by its own ``tau_i`` both multiply ``A`` by an edge-dependent weight,
        so Sinkhorn balancing no longer absorbs a gradient drift, and the
        unequal ``tau_i`` leave a balanced affinity asymmetric even without a
        drift. Here the bandwidth is symmetric and the drift weight ``c`` is
        one number: balanced, the affinity is symmetric without a drift, and
        blind to any drift whose ``A`` is a difference of a potential (exact
        for a linear or quadratic potential, or ``drift_mode="potential"``;
        up to the trapezoid error of ``A`` otherwise). ``tau`` is calibrated
        on the drift-free cost, so the perplexity is that of the symmetric
        affinity; ``c`` (stored as ``drift_weight_``) is the mean over that
        affinity of ``p ||dx||^(p-1) / sqrt(tau_i tau_j)``, the weight the
        default kernel gives ``A`` on an average edge, times ``drift_gain``.
        Default False. Dense only; not with ``drift_mode="frozen"`` (its drift term is not
        antisymmetric) or ``doubly_stochastic="split"``.
    drift_gain : float, optional
        Multiplies ``c`` (``gauge_exact=True`` only). The gauge-exact kernel is
        positive for any drift, so unlike ``max_omega_norm`` this is not bounded
        by admissibility. Default 1.
    sinkhorn_iters, sinkhorn_tol : optional
        Sinkhorn iteration budget / early-stop tolerance on the log-domain
        potentials (only used if ``doubly_stochastic=True``). Default 5000:
        a tight perplexity bandwidth makes the kernel badly conditioned, and
        200 iterations left the marginals of every single-cell dataset here
        0.6-3.6% off. ``marginal_error_`` holds the achieved max relative
        marginal error, and a warning is raised above 1e-4.
    perplexity_iters : int, optional
        Bisection steps for the per-row bandwidth search. Default 50
        (more than enough for float64 precision).
    omega : Tensor of shape (n_samples, n_features), optional
        Default drift, used when ``omega`` isn't passed explicitly to
        ``__call__`` -- lets this affinity be used as a plain
        ``Affinity(X)`` callable (e.g. as ``affinity_in`` of a TorchDR
        ``AffinityMatcher``, which always calls ``affinity_in(X)`` with no
        extra kwargs).
    sparsity : bool, optional
        If True, each row keeps only its ``n_neighbors`` nearest points
        under the directed cost ``d_F(x_i -> .)``; the bandwidth is
        calibrated on those entries (same bisection as the dense path) and
        the call returns ``(values (n, k), indices (n, k))``, TorchDR's
        sparse-affinity format. Default False (dense (n, n) output, as
        before). **Recommended with ``doubly_stochastic=False``**, where it
        is exact up to the truncation. With ``doubly_stochastic=True`` the
        Sinkhorn balancing runs on the kNN support PLUS its reverse edges (a
        point may be nobody's nearest neighbour, and a column with no
        entries cannot receive its 1/n of mass); rows then have different
        lengths and are padded to the longest one with ~zero entries
        pointing at the row itself. This is a LOCAL variant of balancing,
        not an approximation of the dense one: the dense balanced plan can
        send a row's mass entirely outside its neighbourhood (once its
        neighbours' columns are full), which no local support represents --
        on full pancreas the two differ by a median row TV of 8% at 5x
        perplexity, and on a handful of rows completely, whatever k.
    n_neighbors : int, optional
        Neighbours kept per row when ``sparsity=True``. Default
        ``min(n - 1, ceil(5 * perplexity))``: t-SNE's usual 3x loses up to a
        quarter of a row's mass on heterogeneous data (full pancreas, 30-D
        PCA; max row gap 23% at 3x vs 12% at 5x, mean 2.4% vs 0.5%).
    backend : {None, "keops"}, optional
        How the sparse path finds the neighbours: a dense (n, n) cost
        (None, default) or a KeOps lazy cost with O(n) memory ("keops").
        The returned affinity is identical either way. The dense path
        (``sparsity=False``) only supports ``backend=None`` for now.
    """

    def __init__(
        self,
        perplexity: Union[float, str] = "auto",
        drift_mode: DriftMode = "averaged",
        max_omega_norm: float = 0.95,
        doubly_stochastic: Union[bool, Literal["split"]] = True,
        cost_power: float = 2.0,
        sinkhorn_iters: int = 5000,
        sinkhorn_tol: float = 1e-9,
        perplexity_iters: int = 50,
        omega: Optional[torch.Tensor] = None,
        sparsity: bool = False,
        n_neighbors: Optional[int] = None,
        omega_scale: Optional[float] = None,
        gauge_exact: bool = False,
        drift_gain: float = 1.0,
        metric: str = "sqeuclidean",
        device: str = "auto",
        backend: Optional[str] = None,
        verbose: bool = False,
        compile: bool = False,
        _pre_processed: bool = False,
    ):
        if backend not in (None, "keops"):
            raise ValueError(
                f"[EntropicRandersAffinity] backend must be None or 'keops', got {backend!r}."
            )
        if backend == "keops" and not sparsity:
            raise NotImplementedError(
                "[EntropicRandersAffinity] backend='keops' currently requires "
                "sparsity=True (a lazy dense affinity is not implemented yet)."
            )
        if doubly_stochastic == "split" and sparsity:
            raise NotImplementedError(
                "[EntropicRandersAffinity] doubly_stochastic='split' is dense only "
                "(sparsity=False)."
            )
        if doubly_stochastic not in (True, False, "split"):
            raise ValueError(
                "[EntropicRandersAffinity] doubly_stochastic must be True, False or "
                f"'split', got {doubly_stochastic!r}."
            )
        if drift_gain != 1.0 and not gauge_exact:
            raise ValueError("[EntropicRandersAffinity] drift_gain needs gauge_exact=True.")
        if gauge_exact and (sparsity or doubly_stochastic == "split" or drift_mode == "frozen"):
            raise NotImplementedError(
                "[EntropicRandersAffinity] gauge_exact=True is dense only (sparsity=False) and "
                "needs doubly_stochastic=True or False and an antisymmetric drift term "
                "(drift_mode 'averaged' or 'potential')."
            )
        if metric != "sqeuclidean":
            raise NotImplementedError(
                "[EntropicRandersAffinity] only metric='sqeuclidean' is "
                "supported (the Randers cost is built directly on Euclidean "
                "coordinates)."
            )
        super().__init__(
            metric=metric, zero_diag=False, device=device, backend=backend,
            verbose=verbose, compile=compile, _pre_processed=_pre_processed,
        )
        if not 0.0 < max_omega_norm < 1.0:
            raise ValueError(
                "[EntropicRandersAffinity] max_omega_norm must be in (0, 1) "
                f"(the Randers admissibility bound), got {max_omega_norm}."
            )
        self.perplexity = perplexity
        self.drift_mode = drift_mode
        self.max_omega_norm = max_omega_norm
        self.doubly_stochastic = doubly_stochastic
        self.sinkhorn_iters = sinkhorn_iters
        self.sinkhorn_tol = sinkhorn_tol
        self.perplexity_iters = perplexity_iters
        self._omega_default = omega
        self.sparsity = sparsity
        self.n_neighbors = n_neighbors
        self.omega_scale = omega_scale
        self.cost_power = cost_power
        self.gauge_exact = gauge_exact
        self.drift_gain = drift_gain

    def _calibrate_bandwidth(self, C: torch.Tensor, target_perplexity: float) -> torch.Tensor:
        """Per-row bisection for tau such that softmax(-C/tau) has the
        target perplexity, vectorised across all rows at once. ``C`` must
        already have +inf on the diagonal (self excluded)."""
        n = C.shape[0]
        c_min = C.min(dim=1, keepdim=True).values
        c_shifted = C - c_min  # numerical stability only; doesn't change softmax
        lo = torch.full((n, 1), 1e-6, dtype=C.dtype, device=C.device)
        hi = torch.full((n, 1), 1e6, dtype=C.dtype, device=C.device)
        for _ in range(self.perplexity_iters):
            tau = 0.5 * (lo + hi)
            log_p = torch.log_softmax(-c_shifted / tau, dim=1)
            p = log_p.exp()
            H = -torch.where(p > 0, p * log_p, 0.0).sum(dim=1, keepdim=True)
            too_low = H.exp() < target_perplexity
            lo = torch.where(too_low, tau, lo)
            hi = torch.where(too_low, hi, tau)
        return (0.5 * (lo + hi)).squeeze(1)

    def _check_marginals(self, row_sums: torch.Tensor, col_sums: torch.Tensor, n: int):
        err = max((row_sums * n - 1).abs().max().item(), (col_sums * n - 1).abs().max().item())
        self.marginal_error_ = err
        if not err <= 1e-4:
            warnings.warn(
                f"[EntropicRandersAffinity] Sinkhorn did not reach the "
                f"marginals (max relative error {err:.2e} after "
                f"{self.sinkhorn_iters} iterations); increase sinkhorn_iters"
                f"{' or n_neighbors' if self.sparsity else ''}.", stacklevel=4)

    def _sinkhorn_log(self, log_K: torch.Tensor) -> torch.Tensor:
        """Dense log-domain Sinkhorn to uniform marginals 1/n (``log_K`` has
        -inf where the kernel is zero, e.g. the diagonal). Returns log P."""
        f, g = self._sinkhorn_potentials(log_K)
        log_P = log_K + f[:, None] + g[None, :]
        P = log_P.exp()
        self._check_marginals(P.sum(1), P.sum(0), log_K.shape[0])
        return log_P

    def _sinkhorn_potentials(self, log_K: torch.Tensor):
        """Log-domain Sinkhorn potentials (f, g) with exp(log_K + f_i + g_j)
        having uniform marginals 1/n."""
        n = log_K.shape[0]
        log_a = -math.log(n)
        f = log_K.new_zeros(n)
        g = log_K.new_zeros(n)
        for _ in range(self.sinkhorn_iters):
            f_new = log_a - torch.logsumexp(log_K + g[None, :], dim=1)
            g = log_a - torch.logsumexp(log_K + f_new[:, None], dim=0)
            done = (f_new - f).abs().max() < self.sinkhorn_tol
            f = f_new
            if done:
                break
        return f, g

    def __call__(self, X, log: bool = False, return_indices: Optional[bool] = None,
                 **kwargs):
        """Dense mode (default): the (n, n) affinity, as before (or
        ``(affinity, None)`` if ``return_indices=True``). Sparse mode:
        ``(values (n, k), indices (n, k))`` (just ``values`` if
        ``return_indices=False``)."""
        if not self.sparsity:
            out = super().__call__(X, log=log, **kwargs)
            return (out, None) if return_indices else out
        if not self._pre_processed:
            X = to_torch(X)
        log_P, indices = self._compute_sparse_log_affinity(X, **kwargs)
        values = log_P if log else log_P.exp()
        return values if return_indices is False else (values, indices)

    def _prepare(self, X: torch.Tensor, omega: Optional[torch.Tensor]):
        """Move X to the compute device/dtype and return it with the
        admissible, sign-flipped drift used in the cost."""
        device = self._get_compute_device(X)
        dtype = self._get_dtype(X)
        X = X.to(device=device, dtype=dtype)
        if omega is None:
            omega = self._omega_default
        if self.drift_mode == "potential":
            n = X.shape[0]
            psi = (X.new_zeros(n) if omega is None else
                   torch.as_tensor(omega, dtype=dtype, device=device).reshape(-1))
            if psi.shape[0] != n:
                raise ValueError(
                    f"[EntropicRandersAffinity] a potential needs one value per point "
                    f"({n}), got {psi.shape[0]}."
                )
            # same sign convention as below: the cost uses -psi, so moving up
            # the forward potential is cheaper
            scale = 1.0 if self.omega_scale is None else self.omega_scale
            return X, -scale * psi
        if omega is None:
            omega = torch.zeros_like(X)
        else:
            omega = torch.as_tensor(omega, dtype=dtype, device=device)
            if omega.shape != X.shape:
                raise ValueError(
                    f"[EntropicRandersAffinity] omega has shape "
                    f"{tuple(omega.shape)}, expected {tuple(X.shape)}."
                )
        # Sign convention: moving WITH the given drift should be CHEAPER
        # (favoured), but d_F(x->y) = ||y-x|| + omega(x)^T(y-x) makes moving
        # ALIGNED with omega more expensive, not less -- so the admissible
        # field actually used in the cost is -omega, not omega.
        if self.omega_scale is None:
            return X, rescale_admissible(-omega, self.max_omega_norm)
        scaled = -self.omega_scale * omega
        top = scaled.norm(dim=-1).max().item() if scaled.numel() else 0.0
        if top > self.max_omega_norm:
            raise ValueError(
                f"[EntropicRandersAffinity] omega_scale * ||omega|| reaches {top:.3f} > "
                f"max_omega_norm={self.max_omega_norm} (Randers admissibility)."
            )
        return X, scaled

    def _target_perplexity(self, n: int) -> float:
        return math.sqrt(n) if self.perplexity == "auto" else float(self.perplexity)

    def _compute_sparse_log_affinity(self, X: torch.Tensor,
                                     omega: Optional[torch.Tensor] = None):
        """Row-stochastic affinity restricted to each row's k nearest points
        under d_F(x_i -> .); returns (log P (n, k), indices (n, k)), with
        the same overall scale as the dense path (entries sum to 1)."""
        n = self._get_n_samples(X)
        X, omega_scaled = self._prepare(X, omega)
        target_perp = self._target_perplexity(n)
        k = self.n_neighbors or min(n - 1, math.ceil(5 * target_perp))
        if not target_perp < k:
            raise ValueError(
                f"[EntropicRandersAffinity] perplexity {target_perp:.1f} must be "
                f"smaller than n_neighbors={k}."
            )
        d, indices = randers_knn(X, omega_scaled, k, mode=self.drift_mode,
                                 backend=self.backend)
        C = d ** self.cost_power
        tau = self._calibrate_bandwidth(C, target_perp)
        c_min = C.min(dim=1).values
        if not self.doubly_stochastic:
            log_K = -(C - c_min[:, None]) / tau.unsqueeze(1)
            log_P = log_K - torch.logsumexp(log_K, dim=1, keepdim=True) - math.log(n)
            return log_P.clamp_min(math.log(1e-300)), indices

        # Balanced: kNN support + reverse edges (symmetric support, every
        # point has >= k entries in its row and in its column).
        rows_k = torch.arange(n, device=X.device).repeat_interleave(k)
        cols_k = indices.reshape(-1)
        keys = torch.unique(torch.cat([rows_k * n + cols_k, cols_k * n + rows_k]))  # row-major
        rows, cols = keys // n, keys % n
        C_e = randers_distance_pairs(X, omega_scaled, rows, cols,
                                     mode=self.drift_mode) ** self.cost_power
        log_k = -(C_e - c_min[rows]) / tau[rows]
        log_p = self._sparse_sinkhorn(rows, cols, log_k, n)

        counts = torch.bincount(rows, minlength=n)
        width = int(counts.max())
        pos = torch.arange(rows.shape[0], device=X.device) - (counts.cumsum(0) - counts)[rows]
        log_P = log_p.new_full((n, width), math.log(1e-300))
        log_P[rows, pos] = log_p.clamp_min(math.log(1e-300))
        idx = torch.arange(n, device=X.device)[:, None].repeat(1, width)
        idx[rows, pos] = cols
        return log_P, idx

    def _sparse_sinkhorn(self, rows: torch.Tensor, cols: torch.Tensor, log_k: torch.Tensor,
                         n: int) -> torch.Tensor:
        """Log-domain Sinkhorn on an edge list, to uniform marginals 1/n.
        Returns log P on the edges; warns if the marginals are not met."""
        log_a = -math.log(n)
        f = log_k.new_zeros(n)
        g = log_k.new_zeros(n)
        for _ in range(self.sinkhorn_iters):
            f_new = log_a - _segment_logsumexp(log_k + g[cols], rows, n)
            g = log_a - _segment_logsumexp(log_k + f_new[rows], cols, n)
            done = (f_new - f).abs().max() < self.sinkhorn_tol
            f = f_new
            if done:
                break
        log_p = log_k + f[rows] + g[cols]
        p = log_p.exp()
        self._check_marginals(p.new_zeros(n).scatter_add(0, rows, p),
                              p.new_zeros(n).scatter_add(0, cols, p), n)
        return log_p

    def _compute_log_affinity(self, X: torch.Tensor, omega: Optional[torch.Tensor] = None):
        n = self._get_n_samples(X)
        X, omega_scaled = self._prepare(X, omega)
        device = X.device
        diag_mask = torch.eye(n, dtype=torch.bool, device=device)

        if self.gauge_exact:
            log_K = self._gauge_exact_log_kernel(X, omega_scaled, diag_mask)
        else:
            C = randers_distance(X, omega_scaled, mode=self.drift_mode) ** self.cost_power
            C = C.masked_fill(diag_mask, float("inf"))

            if self.doubly_stochastic == "split":
                return self._split_log_affinity(C, diag_mask)

            tau = self._calibrate_bandwidth(C, self._target_perplexity(n))
            c_min = C.min(dim=1, keepdim=True).values
            log_K = (-(C - c_min) / tau.unsqueeze(1)).masked_fill(diag_mask, -math.inf)

        if self.doubly_stochastic:
            log_P = self._sinkhorn_log(log_K)
        else:
            log_P = log_K - torch.logsumexp(log_K, dim=1, keepdim=True) - math.log(n)

        return log_P.clamp_min(math.log(1e-300))

    def _gauge_exact_log_kernel(self, X: torch.Tensor, omega_scaled: torch.Tensor,
                                diag_mask: torch.Tensor) -> torch.Tensor:
        """``-||dx||^p / sqrt(tau_i tau_j) - c A_ij`` (``gauge_exact=True``),
        -inf on the diagonal: a symmetric kernel times ``exp(-c A)``."""
        p = self.cost_power
        S = randers_distance(X, torch.zeros_like(X))  # Euclidean distances
        S = 0.5 * (S + S.T)                           # symmetric to the last bit
        Sp = (S ** p).masked_fill(diag_mask, float("inf"))
        tau = self._calibrate_bandwidth(Sp, self._target_perplexity(X.shape[0]))
        inv = (tau[:, None] * tau[None, :]).rsqrt()
        log_S = (-Sp * inv).masked_fill(diag_mask, -math.inf)
        w = (p * S.clamp_min(1e-12) ** (p - 1) * inv).masked_fill(diag_mask, 0.0)
        self.tau_ = tau
        self.drift_weight_ = self.drift_gain * float((torch.softmax(log_S, dim=1) * w).sum(1).mean())
        A = drift_term(X, omega_scaled, mode=self.drift_mode)
        return (log_S - self.drift_weight_ * A).masked_fill(diag_mask, -math.inf)

    def _split_log_affinity(self, C: torch.Tensor, diag_mask: torch.Tensor) -> torch.Tensor:
        """Balanced on the symmetric part of the cost, row-stochastic on the
        antisymmetric part (``doubly_stochastic="split"``)."""
        n = C.shape[0]
        S = 0.5 * (C + C.T)  # +inf on the diagonal stays +inf
        tau = self._calibrate_bandwidth(S, self._target_perplexity(n)).unsqueeze(1)
        s_min = S.min(dim=1, keepdim=True).values
        log_Ks = (-(S - s_min) / tau).masked_fill(diag_mask, -math.inf)
        f, g = self._sinkhorn_potentials(log_Ks)
        Ps = (log_Ks + f[:, None] + g[None, :]).exp()
        self._check_marginals(Ps.sum(1), Ps.sum(0), n)
        self.tau_ = tau.squeeze(1)
        self.col_potential_ = g
        # S + A = C: the tilt by exp(-A/tau) of the balanced kernel, row-normalised
        # (the row potential f cancels in the row normalisation)
        log_K = (g[None, :] - (C - s_min) / tau).masked_fill(diag_mask, -math.inf)
        log_P = log_K - torch.logsumexp(log_K, dim=1, keepdim=True) - math.log(n)
        P = log_P.exp()
        self.col_sums_ = P.sum(0) * n  # in-degree: 1 everywhere iff no drift
        return log_P.clamp_min(math.log(1e-300))


# ===========================================================================
# Output side: embedding-space Randers kernel with a pluggable flow network
# ===========================================================================

class RandersAffinity(NormalizedStudentAffinity):
    r"""Asymmetric Student-t-like output kernel for an embedding, built
    from the closed-form Randers distance with drift supplied by a
    pluggable ``flow`` network (``flowsne.flows``):

    .. math::
        d_F(z_i \to z_j) = \lVert z_j - z_i \rVert
        + \omega_\theta(z_i, z_j)^\top (z_j - z_i)

    where the drift term uses either endpoint's ``flow(z)`` alone
    (``drift_mode="frozen"``) or their average (``drift_mode="averaged"``,
    default -- see ``distances.py``). A plain symmetric output kernel is
    provably blind to any asymmetry in the input affinity (a cross-entropy
    loss against it only ever depends on the symmetric part
    :math:`P+P^\top`); this is the fix.

    ``flow`` can be anything: ``flowsne.flows.ConstantFlow`` recovers the
    "canonical Randers" global-drift construction of Finsler MDS (Dagès et
    al., CVPR 2025); ``mlp_flow`` / ``input_std_norm_flow`` / ``rff_flow``
    give a position-varying drift of increasing architectural
    sophistication. Any custom ``nn.Module`` mapping
    ``(n, n_components) -> (n, n_components)`` works -- ``RandersAffinity``
    applies the admissibility reparametrisation itself
    (``distances.bounded_direction``), so the network's own output is raw
    and unconstrained.

    ``drift_mode="potential"``: the drift is a gradient, omega = grad(h), and
    the distance is the exact ``||z_j - z_i|| + h(z_j) - h(z_i)``. ``flow``
    then maps ``(n, n_components) -> (n, 1)`` and must be 1-Lipschitz
    (``flowsne.flows.potential_flow`` is, by construction); the potential is
    ``h = max_omega_norm * flow(z)`` (``potential_at``), so it is
    ``max_omega_norm``-Lipschitz everywhere, not only at the points.
    ``omega_at`` returns grad(h) (autograd), with the same sign convention:
    the favoured direction is ``-omega_at(Z)``, i.e. down h; ``-h`` is the
    forward landscape.

    ``drift_mode="stream"`` (2-D embeddings only): the drift is
    divergence-free by construction, omega = J grad(h) with J the +90 degree
    rotation, i.e. omega = (-dh/dz_2, dh/dz_1), so div omega = 0 exactly for
    any h. Admissibility cannot come from a pointwise squashing, which would
    break the zero divergence. ``stream_bound="global"`` (default): h is an
    unconstrained scalar network (default ``scalar_flow(2)``) and the whole
    field is rescaled by one factor, omega = max_omega_norm J grad h /
    max(1, max_i ||grad h(z_i)||) over the rows passed in (evaluate it on the
    whole embedding); ``stream_bound="lipschitz"``: h = max_omega_norm *
    flow(z) with a 1-Lipschitz flow (default ``potential_flow(2,
    scale_equivariant=True)``), so ||omega|| <= max_omega_norm everywhere,
    not only at the rows (a rotation keeps norms). On the sphere vortex the
    global bound recovers the direction as well as the free flow; the
    Lipschitz one gives a weaker field (a 1-Lipschitz Tanh network struggles
    to keep ||grad h|| near its bound over large regions, which a strong
    vortex needs). ``stream_function_at`` returns the h with omega = J grad h.
    The distance is the averaged closed form. Streamlines are the level sets
    of h and the vorticity is the Laplacian of h. Under a balanced input
    affinity the loss does not reward the gradient part of the drift to first
    order (``article/ICML``), so this mode drops a direction the data cannot
    identify; under a row-stochastic input it loses the gradient channel.

    Fit ``(Z, flow.parameters())`` jointly via
    ``flowsne.embedding.JointAffinityMatcher`` -- an ordinary, single-loop
    optimisation (``flow(Z)`` is just an ordinary differentiable function
    composed into the forward pass, no inner loop or implicit-function
    backward needed).

    Parameters
    ----------
    n_components : int
        Embedding dimension -- must match the embedding method's own
        ``n_components``, and the ``flow`` network's input/output size.
    flow : nn.Module, optional
        The drift network. Default ``mlp_flow(n_components)`` (a small
        zero-initialised Tanh MLP), or ``potential_flow(n_components)`` with
        ``drift_mode="potential"`` or ``"stream"``.
    drift_mode : {"frozen", "averaged", "potential", "stream"}, optional
        Default "averaged".
    max_omega_norm : float, optional
        Admissibility bound :math:`\rho` on :math:`\lVert\omega\rVert`.
        Default 0.95.
    backend : {None, "keops"}, optional
        Dense (n, n) cost (None, default) or a KeOps LazyTensor with O(n)
        memory ("keops"); ``self(Z)`` then returns a LazyTensor, and
        ``cross_entropy`` computes its normaliser lazily. Same values and
        gradients either way.
    degrees_of_freedom, zero_diag, normalization_dim, device, verbose,
    compile, _pre_processed : see ``torchdr.NormalizedStudentAffinity``.
    """

    n_components: int

    def __init__(
        self,
        n_components: int,
        flow: Optional[nn.Module] = None,
        drift_mode: Union[DriftMode, Literal["stream"]] = "averaged",
        max_omega_norm: float = 0.95,
        degrees_of_freedom: float = 1.0,
        zero_diag: bool = True,
        normalization_dim: Union[int, Tuple[int, ...]] = (0, 1),
        device: str = "auto",
        backend: Optional[str] = None,
        verbose: bool = False,
        compile: bool = False,
        _pre_processed: bool = False,
        stream_bound: Literal["lipschitz", "global"] = "global",
        output_norm: Literal["global", "row", "split"] = "global",
        split_sinkhorn_iters: int = 20,
    ):
        if backend not in (None, "keops"):
            raise ValueError(
                f"[RandersAffinity] backend must be None or 'keops', got {backend!r}."
            )
        if output_norm not in ("global", "row", "split"):
            raise ValueError(f"[RandersAffinity] output_norm must be 'global', 'row' or 'split', "
                             f"got {output_norm!r}.")
        if output_norm != "global" and backend is not None:
            raise NotImplementedError("[RandersAffinity] output_norm='row'/'split' is dense only.")
        super().__init__(
            degrees_of_freedom=degrees_of_freedom, metric="sqeuclidean",
            zero_diag=zero_diag, device=device, backend=backend, verbose=verbose,
            normalization_dim=normalization_dim, compile=compile,
            _pre_processed=_pre_processed,
        )
        if not 0.0 < max_omega_norm < 1.0:
            raise ValueError(
                "[RandersAffinity] max_omega_norm must be in (0, 1) (the "
                f"Randers admissibility bound), got {max_omega_norm}."
            )
        if drift_mode == "stream" and n_components != 2:
            raise ValueError(
                "[RandersAffinity] drift_mode='stream' (omega = J grad h) is 2-D only, "
                f"got n_components={n_components}."
            )
        if stream_bound not in ("lipschitz", "global"):
            raise ValueError(f"[RandersAffinity] stream_bound must be 'lipschitz' or 'global', "
                             f"got {stream_bound!r}.")
        self.stream_bound = stream_bound
        self.output_norm = output_norm
        self.split_sinkhorn_iters = split_sinkhorn_iters
        self._h_warm = None
        self.n_components = n_components
        self.drift_mode = drift_mode
        # what the distance functions are called with: the stream mode is a
        # parametrisation of the drift, its distance is the averaged closed form
        self._distance_mode = "averaged" if drift_mode == "stream" else drift_mode
        self.max_omega_norm = max_omega_norm
        if flow is None:
            if drift_mode == "stream" and stream_bound == "global":
                flow = scalar_flow(n_components)
            elif drift_mode == "stream":
                flow = potential_flow(n_components, scale_equivariant=True)
            elif drift_mode == "potential":
                flow = potential_flow(n_components)
            else:
                flow = mlp_flow(n_components)
        self.flow = flow

    def _scalar(self, Z: torch.Tensor) -> torch.Tensor:
        return self.max_omega_norm * self.flow(Z).reshape(Z.shape[0])

    def potential_at(self, Z: torch.Tensor) -> torch.Tensor:
        """The fitted potential h at every row of ``Z``, shape (n,)
        (``drift_mode="potential"`` only)."""
        if self.drift_mode != "potential":
            raise ValueError("[RandersAffinity] potential_at needs drift_mode='potential'.")
        return self._scalar(Z)

    def stream_function_at(self, Z: torch.Tensor) -> torch.Tensor:
        """The fitted stream function h at every row of ``Z``, shape (n,)
        (``drift_mode="stream"`` only): omega = J grad h, its level sets are
        the streamlines."""
        if self.drift_mode != "stream":
            raise ValueError("[RandersAffinity] stream_function_at needs drift_mode='stream'.")
        if self.stream_bound == "lipschitz":
            return self._scalar(Z)
        with torch.no_grad():
            return self.flow(Z).reshape(Z.shape[0]) * self._global_factor(Z)

    def _global_factor(self, Z: torch.Tensor, g: Optional[torch.Tensor] = None) -> torch.Tensor:
        """max_omega_norm / max(1, max_i ||grad h(z_i)||) (``stream_bound="global"``)."""
        if g is None:
            with torch.enable_grad():
                Zg = Z.detach().requires_grad_(True)
                g = torch.autograd.grad(self.flow(Zg).sum(), Zg)[0]
        return self.max_omega_norm / g.norm(dim=1).max().clamp_min(1.0)

    def _stream_field(self, Z: torch.Tensor, detach_scale: bool = False) -> torch.Tensor:
        """omega = J grad h at the rows of ``Z``, differentiable in the flow's
        parameters and in ``Z`` (double backward) when grad is enabled;
        detached otherwise. ``detach_scale``: hold the global factor fixed
        (``stream_bound="global"``), e.g. to differentiate the field itself."""
        outer = torch.is_grad_enabled()
        with torch.enable_grad():
            Zg = Z if Z.requires_grad else Z.detach().requires_grad_(True)
            if self.stream_bound == "lipschitz":
                g = torch.autograd.grad(self._scalar(Zg).sum(), Zg, create_graph=outer)[0]
            else:
                g = torch.autograd.grad(self.flow(Zg).sum(), Zg, create_graph=outer)[0]
                c = self._global_factor(Zg, g)
                g = g * (c.detach() if detach_scale else c)
        omega = torch.stack([-g[:, 1], g[:, 0]], dim=1)
        return omega if outer else omega.detach()

    def _field(self, Z: torch.Tensor) -> torch.Tensor:
        """What the distance functions take: the potential (n,) or the
        admissible drift (n, d)."""
        if self.drift_mode == "potential":
            field = self.potential_at(Z)
        elif self.drift_mode == "stream":
            field = self._stream_field(Z)
        else:
            field = self.omega_at(Z)
        return field.to(dtype=Z.dtype, device=Z.device)

    def omega_at(self, Z: torch.Tensor) -> torch.Tensor:
        """The fitted drift field at every row of ``Z`` -- for inspecting
        or plotting (e.g. as a quiver plot over the embedding). NOTE the
        sign convention: under d_F(z_i->z_j) = ||dz|| + omega(z_i)^T dz, a
        correctly-fit omega points AWAY from the direction the affinity
        favours (moving with omega makes the distance larger, not
        smaller) -- plot ``-omega_at(Z)`` for the "flow direction", not the
        raw value. With ``drift_mode="potential"``: grad(h) by autograd;
        ``"stream"``: J grad(h) (both detached, also under ``torch.no_grad``)."""
        if self.drift_mode == "stream":
            return self._stream_field(Z).detach()
        if self.drift_mode == "potential":
            with torch.enable_grad():
                Zg = Z.detach().requires_grad_(True)
                return torch.autograd.grad(self.potential_at(Zg).sum(), Zg)[0]
        raw = self.flow(Z)
        return bounded_direction(raw, self.max_omega_norm, dim=-1)

    def _distance_matrix(self, Z: torch.Tensor, k=None, return_indices: bool = False):
        if k is not None or return_indices:
            raise NotImplementedError(
                f"[{type(self).__name__}] sparsity/backend kNN is not "
                "supported; this affinity is dense-only."
            )
        n, m = Z.shape
        if m != self.n_components:
            raise ValueError(
                f"[{type(self).__name__}] embedding has {m} dimensions, "
                f"expected n_components={self.n_components}."
            )
        return self._cost(Z, self._field(Z))

    def _cost(self, Z: torch.Tensor, omega_field: torch.Tensor):
        """Squared Randers cost, dense or lazy, diagonal excluded with a
        large finite sentinel if ``zero_diag``."""
        n = Z.shape[0]
        if self.backend == "keops":
            from torchdr.utils import identity_matrix

            C_F = randers_distance_lazy(Z, omega_field, mode=self._distance_mode) ** 2
            if self.zero_diag:
                C_F = C_F + identity_matrix(n, keops=True, device=Z.device, dtype=Z.dtype) * 1e12
            return C_F
        d_F = randers_distance(Z, omega_field, mode=self._distance_mode)
        C_F = d_F ** 2

        if self.zero_diag:
            # A large *finite* sentinel, not literal inf: matches TorchDR's
            # own `pairwise_distances(..., exclude_diag=True)` convention --
            # `0 * (-inf)` is `nan` in a cross-entropy loss, `0 * (a large
            # finite number)` is `0`.
            diag_mask = torch.eye(n, dtype=torch.bool, device=Z.device)
            C_F = C_F.masked_fill(diag_mask, 1e12)

        return C_F

    def _log_kernel(self, C):
        """Unnormalised Student log-kernel, as in NormalizedStudentAffinity."""
        nu = self.degrees_of_freedom
        return -0.5 * (nu + 1) * (C / nu + 1).log()

    def _log_q_rows(self, Z: torch.Tensor) -> torch.Tensor:
        """Dense log Q for ``output_norm="row"`` / ``"split"``: the Randers
        Student log-kernel L (whose symmetric and antisymmetric parts are the
        symmetric Student factor and the tilt), row-normalised to 1/n, plus,
        for "split", column potentials h from Sinkhorn-balancing the symmetric
        part (L + L^T)/2 to uniform marginals -- the mirror of the input
        ``doubly_stochastic="split"``. Sinkhorn is unrolled
        (``split_sinkhorn_iters`` steps, warm-started from the previous call)
        so the gradient flows through h."""
        n = Z.shape[0]
        L = self._log_kernel(self._cost(Z, self._field(Z)))
        diag = torch.eye(n, dtype=torch.bool, device=Z.device)
        L = L.masked_fill(diag, -1e4)  # finite: 0 * L stays 0 on the diagonal
        if self.output_norm == "split":
            Ls = 0.5 * (L + L.T)
            log_a = -math.log(n)
            h = (Z.new_zeros(n) if self._h_warm is None or self._h_warm.shape[0] != n
                 else self._h_warm.to(Z))
            for _ in range(self.split_sinkhorn_iters):
                f = log_a - torch.logsumexp(Ls + h[None, :], dim=1)
                h = log_a - torch.logsumexp(Ls + f[:, None], dim=0)
            self._h_warm = h.detach()
            L = L + h[None, :]
        return L, torch.logsumexp(L, dim=1) + math.log(n)  # log Q = L - log_norm[:, None]

    def _compute_log_affinity(self, X: torch.Tensor):
        if self.output_norm == "global":
            return super()._compute_log_affinity(X)
        L, log_norm = self._log_q_rows(X)
        return L - log_norm[:, None]

    def cross_entropy(self, Z: torch.Tensor, P: torch.Tensor,
                      indices: Optional[torch.Tensor] = None,
                      exaggeration: float = 1.0) -> torch.Tensor:
        r"""Cross-entropy :math:`-\sum_{ij} P_{ij} \log Q_{ij}` against this
        kernel, with ``Q`` normalised over all pairs.

        Dense ``P`` (n, n), ``indices=None``: the plain formula. Sparse ``P``
        (n, k) with ``indices`` (n, k) (``EntropicRandersAffinity(sparsity=
        True)`` output): attraction on the kept entries plus
        :math:`(\sum P)\,\log Z`, the normaliser over all pairs computed
        densely or lazily (``backend="keops"``) -- never an (n, n) tensor in
        the KeOps case. Exactly equal to the dense loss on the densified P.
        ``exaggeration`` multiplies the attraction term only (early
        exaggeration); 1 gives the cross-entropy itself.
        """
        if self.output_norm != "global":
            if indices is not None:
                raise NotImplementedError("[RandersAffinity] output_norm='row'/'split' needs a dense P.")
            L, log_norm = self._log_q_rows(Z)
            return -exaggeration * (P * L).sum() + (P.sum(1) * log_norm).sum()
        if self.normalization_dim not in ((0, 1), (1, 0)):
            raise NotImplementedError(
                "[RandersAffinity] cross_entropy assumes normalization_dim=(0, 1)."
            )
        omega = self._field(Z)
        log_kernel = self._log_kernel(self._cost(Z, omega))
        if self.backend == "keops":
            log_Z = torch.logsumexp(log_kernel.logsumexp(dim=1).reshape(-1), dim=0)
        else:
            log_Z = torch.logsumexp(log_kernel.reshape(-1), dim=0)
        if indices is None:
            if self.backend == "keops":
                raise NotImplementedError(
                    "[RandersAffinity] a dense P with backend='keops' would need "
                    "the (n, n) kernel; pass a sparse P with its indices."
                )
            return -exaggeration * (P * log_kernel).sum() + P.sum() * log_Z
        d = randers_distance_indexed(Z, omega, indices, mode=self._distance_mode)
        return -exaggeration * (P * self._log_kernel(d ** 2)).sum() + P.sum() * log_Z
