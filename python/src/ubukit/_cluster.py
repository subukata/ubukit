"""Partitional clustering on the shared engine.

The fuzzy and rough c-means define how memberships follow from squared
distances and run the standard step; k-means runs Lloyd's step with
Hamerly's bounds. See docs/algorithms.md for the update equations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.spatial import cKDTree

from ._core import (
    TINY,
    Assign,
    Data,
    Engine,
    Init,
    Loop,
    Result,
    Schedule,
    Step,
    Steps,
    Tolerance,
    Update,
    as_data,
    check_float,
    check_int,
    check_max_iter,
    fitted,
    iterate,
    label_mean,
    label_sums,
    lloyd,
    nearest,
    numba_kernels,
    softmin,
    sq_norms,
    sqdist,
    start,
    start_fixed,
    unchanged,
    weighted_mean,
)


def kmeans(
    X: ArrayLike,
    k: int,
    *,
    init: Init = "k-means++",
    max_iter: int | None = 300,
    seed: int | None = None,
    engine: Engine = "numpy",
) -> Steps:
    """Lloyd's k-means; distance ties go to the lowest center index.

    Iterates with Hamerly's (2010) bounds, which skip only distance
    computations that cannot change a label, so the iterates are Lloyd's.

    Args:
        X: (N, D) data.
        k: number of clusters.
        init: ``"k-means++"`` or a (k, D) array of initial centers.
        max_iter: iteration limit (None: none); stops earlier at a fixed point.
        seed: seed for k-means++.
        engine: ``"numba"`` assigns the points in a compiled loop, in parallel
            (``pip install 'ubukit[numba]'``): the same labels and iterations,
            and centers and history equal to rounding, as its distances are
            direct differences where NumPy's are BLAS products.
    """
    kernels = numba_kernels(engine)
    max_iter = check_max_iter(max_iter)
    data, V = start(X, k, init, seed)

    def view(loop):
        return fitted(loop, loop.state[0].copy())

    step = _hamerly(kernels)
    return (yield from iterate(data, V, step, stopping=Tolerance(0.0, max_iter), view=view))


def _hamerly(kernels: ModuleType | None) -> Step:
    """Lloyd's step with Hamerly's bounds; the state is (labels, lower bounds).

    A point keeps its label without computing its other distances when its
    exact distance to its center is below either half the distance from that
    center to the nearest other one (which proves the center nearest, for any
    labeling) or a lower bound on its distance to every other center: the
    second-nearest distance when last computed, minus how far the other
    centers have moved since. Points within 1e-9 of a bound are recomputed,
    so rounding never decides a label. The bounds hold for one data set, so
    new data start them again (iterate keeps no state by default). With
    ``kernels``, the assignment runs as their compiled loop.
    """

    def step(
        data: Data, V: np.ndarray, state: tuple[np.ndarray, np.ndarray] | None, t: int
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], float]:
        X, xx = data.X, data.xx
        n, k = len(X), len(V)
        # Copies: a state once returned is never modified (see iterate).
        labels, lower = (
            (state[0].copy(), state[1].copy()) if state else (np.zeros(n, np.intp), np.zeros(n))
        )
        vv = sq_norms(V)
        C = sqdist(V, V, vv, vv)
        np.fill_diagonal(C, np.inf)
        half = 0.5 * np.sqrt(C.min(axis=1))
        if kernels:
            own = kernels.hamerly_assign(X, V, labels, lower, half)
        else:
            # Exact squared distances to the assigned centers: the objective,
            # and the quantity the bounds are compared with.
            own = xx + vv[labels] - 2.0 * np.einsum("ij,ij->i", X, V[labels])
            np.maximum(own, 0.0, out=own)
            bound = np.maximum(half[labels], lower)
            far = np.flatnonzero(own >= (bound * (1.0 - 1e-9)) ** 2)
            if len(far):
                D = sqdist(X[far], V, xx[far], vv)
                nearest, rows = D.argmin(axis=1), np.arange(len(far))
                labels[far], own[far] = nearest, D[rows, nearest]
                D[rows, nearest] = np.inf  # the second-nearest distance is what remains
                lower[far] = np.sqrt(D.min(axis=1))
        V_new = label_mean(X, labels, V, kernels.label_sums if kernels else label_sums)
        if k > 1:
            moved = np.sqrt(sq_norms(V_new - V))
            top = int(moved.argmax())
            lower = lower - np.where(labels == top, np.partition(moved, -2)[-2], moved[top])
        return V_new, (labels, lower), float(own.sum())

    return step


def apply_kmeans(X: ArrayLike, centers: ArrayLike) -> Steps:
    """The labels of X by the nearest of the fixed ``centers`` (``ubukit.apply.kmeans``).

    Ties go to the lowest index, as in ``kmeans``; ``history`` holds the sum
    of squared distances to the nearest centers.
    """
    data, V, C = start_fixed(X, centers)

    def step(data, V, _, t):
        labels = nearest(data.X, V, data.xx)
        # Direct residuals keep the objective accurate near a center. Bound
        # the gather by feature count and keep the original row reduction.
        block = max(1, 2**16 // V.shape[1])
        squared = np.empty(len(labels))
        for offset in range(0, len(labels), block):
            rows = slice(offset, offset + block)
            diff = V[labels[rows]]
            np.subtract(data.X[rows], diff, out=diff)
            squared[rows] = sq_norms(diff)
        return V, labels, float(squared.sum())

    def view(loop):
        return fitted(loop, loop.state.copy())

    return (yield from iterate(data, V, step, stopping=Schedule(1), view=view, fixed=C))


def fcm(
    X: ArrayLike,
    k: int,
    *,
    m: float = 2.0,
    init: Init = "k-means++",
    max_iter: int | None = 300,
    tol: float = 1e-6,
    seed: int | None = None,
    engine: Engine = "numpy",
) -> Steps:
    """Fuzzy c-means (Bezdek).

    Memberships u_ic are proportional to d_ic^(-2/(m-1)), evaluated as powers
    of the ratios d_min / d_ic <= 1, so every fuzzifier m > 1 uses the same
    stable path. Stops when no center moves more than ``tol`` times the RMS
    radius of X. In high dimensions a large m (from about D/(D-2) for
    isotropic data) can draw every center to the mean of X; see "Degenerate
    solutions" in docs/algorithms.md. ``engine="numba"`` computes the
    memberships and the update's weights in compiled loops, in parallel
    (``pip install 'ubukit[numba]'``), from the same distances, so the results
    equal NumPy's to rounding.
    """
    assign, update = _fcm(m, numba_kernels(engine))
    max_iter, tol = check_max_iter(max_iter), check_float(tol, "tol", 0.0)
    data, V = start(X, k, init, seed)
    step = lloyd(assign, update)
    return (yield from iterate(data, V, step, stopping=Tolerance(tol, max_iter), view=_soft))


def apply_fcm(X: ArrayLike, centers: ArrayLike, *, m: float) -> Steps:
    """The FCM memberships of X for the fixed ``centers`` (``ubukit.apply.fcm``),
    under the m they were trained with."""
    assign, _ = _fcm(m)
    return (yield from _applied(X, centers, assign))


def _fcm(m: float, kernels: ModuleType | None = None) -> tuple[Assign, Update]:
    """FCM's assignment and update for the fuzzifier m (``kernels``: compiled)."""
    m = check_float(m, "m", 1.0, strict=True)

    def assign(_, D):
        if kernels:
            U, d_min, total = kernels.fcm_memberships(D, m)
            return U, float(d_min @ total ** (1.0 - m))
        # (d_min / d)^(2/(m-1)), normalized: the softmax of -log d^2 / (m - 1)
        # without logarithms or exponentials (none at all for m = 2).
        D = np.maximum(D, TINY)
        d_min = D.min(axis=1, keepdims=True)
        U = d_min / D
        U **= 1.0 / (m - 1.0)
        total = U.sum(axis=1, keepdims=True)
        U /= total
        # The largest ratio is 1, so u_max = 1 / total, and the objective at
        # these memberships, sum_c u_ic^m d_ic^2, is d_min^2 u_max^(m-1).
        return U, float(d_min[:, 0] @ total[:, 0] ** (1.0 - m))

    def update(data, U, V):
        # Scaling each column by its maximum leaves the means unchanged and
        # keeps u^m from underflowing to all zeros for large m.
        scale = np.maximum(U.max(axis=0), TINY)
        W = kernels.fcm_weights(U, scale, m) if kernels else (U / scale) ** m
        return weighted_mean(data.X, W, V)

    return assign, update


def efcm(
    X: ArrayLike,
    k: int,
    *,
    tau: float = 1.0,
    init: Init = "k-means++",
    max_iter: int | None = 300,
    tol: float = 1e-6,
    seed: int | None = None,
    engine: Engine = "numpy",
) -> Steps:
    """Entropy-regularized fuzzy c-means (Miyamoto).

    Minimizes sum u d^2 + tau * sum u log u, giving u_ic = softmax_c(-d_ic^2 / tau).
    A tau of at least twice the largest variance of X can draw every center to
    the mean of X; see "Degenerate solutions" in docs/algorithms.md.
    ``engine="numba"`` computes the memberships in a compiled loop, in
    parallel (``pip install 'ubukit[numba]'``), from the same distances, so
    the results equal NumPy's to rounding.
    """
    assign = _efcm(tau, numba_kernels(engine))
    max_iter, tol = check_max_iter(max_iter), check_float(tol, "tol", 0.0)
    data, V = start(X, k, init, seed)
    step = lloyd(assign)
    return (yield from iterate(data, V, step, stopping=Tolerance(tol, max_iter), view=_soft))


def apply_efcm(X: ArrayLike, centers: ArrayLike, *, tau: float) -> Steps:
    """The EFCM memberships of X for the fixed ``centers`` (``ubukit.apply.efcm``),
    under the tau they were trained with."""
    return (yield from _applied(X, centers, _efcm(tau)))


def _efcm(tau: float, kernels: ModuleType | None = None) -> Assign:
    """EFCM's assignment for the temperature tau (``kernels``: compiled)."""
    tau = check_float(tau, "tau", 0.0, strict=True)
    return lambda _, D: softmin(D, tau, "tau", kernels)


def rcm(
    X: ArrayLike,
    k: int,
    *,
    alpha: float = 1.1,
    beta: float = 0.0,
    p: float = 1.0,
    init: Init = "k-means++",
    max_iter: int | None = 300,
    seed: int | None = None,
    engine: Engine = "numpy",
) -> Steps:
    """Rough c-means; ``p != 1`` gives the extended ExRCM.

    Cluster c is admissible for x_i when d_ic^p <= (alpha d_i,min)^p + beta^p,
    and x_i shares unit membership equally among its admissible clusters.
    Stops at a fixed point of the memberships. ``engine="numba"`` computes
    the memberships in a compiled loop, in parallel (``pip install
    'ubukit[numba]'``), from the same distances.
    """
    assign = _rcm(alpha, beta, p, numba_kernels(engine))
    max_iter = check_max_iter(max_iter)
    data, V = start(X, k, init, seed)
    step = lloyd(assign)
    return (yield from iterate(data, V, step, stopping=Tolerance(0.0, max_iter), view=_soft))


def apply_rcm(X: ArrayLike, centers: ArrayLike, *, alpha: float, beta: float, p: float) -> Steps:
    """The rough memberships of X for the fixed ``centers`` (``ubukit.apply.rcm``),
    under the alpha, beta and p they were trained with."""
    return (yield from _applied(X, centers, _rcm(alpha, beta, p)))


def _rcm(alpha: float, beta: float, p: float, kernels: ModuleType | None = None) -> Assign:
    """RCM's assignment: an equal share of each admissible cluster (``kernels``: compiled)."""
    alpha = check_float(alpha, "alpha", 1.0)
    beta = check_float(beta, "beta", 0.0)
    p = check_float(p, "p", 0.0, strict=True)

    def assign(_, D):
        if kernels:
            return kernels.rcm_memberships(D, alpha, beta, p), None
        d = np.sqrt(D)
        a = alpha * d.min(axis=1, keepdims=True)
        # radius = ((alpha d_min)^p + beta^p)^(1/p), scaled to avoid under/overflow.
        large, small = np.maximum(a, beta), np.minimum(a, beta)
        ratio = np.divide(small, large, out=np.zeros_like(large), where=large > 0)
        with np.errstate(over="ignore"):
            radius = large * (1.0 + ratio**p) ** (1.0 / p)
        mask = d <= radius
        return mask / mask.sum(axis=1, keepdims=True), None

    return assign


def rscm(
    X: ArrayLike,
    k: int,
    *,
    delta: float,
    init: Init = "k-means++",
    max_iter: int | None = 300,
    max_edges: int = 10_000_000,
    seed: int | None = None,
) -> Steps:
    """Rough set c-means with normalized upper approximations (πRSCM).

    Each point shares unit membership equally among the clusters represented
    in its delta-neighborhood, including itself. These shares weight the
    center update. Tied labels go to the lowest index.

    Args:
        delta: neighborhood radius (Euclidean, inclusive); required, by name.
        max_edges: refuse graphs with more directed edges than this.
    """
    prepare = _prepare_neighbors(delta, max_edges)
    return (yield from _fit_neighbors(X, k, init, max_iter, seed, _rscm, prepare))


def apply_rscm(
    X: ArrayLike, centers: ArrayLike, *, delta: float, max_edges: int = 10_000_000
) -> Steps:
    """Normalized upper approximations for fixed ``centers`` (``ubukit.apply.rscm``).

    Neighborhoods are built within X, so a point given alone gets the
    nearest-center assignment.
    """
    prepare = _prepare_neighbors(delta, max_edges)
    return (yield from _applied(X, centers, _rscm, prepare))


def rmcm(
    X: ArrayLike,
    k: int,
    *,
    delta: float,
    init: Init = "k-means++",
    max_iter: int | None = 300,
    max_edges: int = 10_000_000,
    seed: int | None = None,
) -> Steps:
    """Rough membership c-means.

    With P the row-normalized delta-neighborhood graph (self included) and H
    the one-hot nearest-center assignment, memberships are R = P H.

    Args:
        delta: neighborhood radius (Euclidean, inclusive); required, by name.
        max_edges: refuse graphs with more directed edges than this.
    """
    prepare = _prepare_neighbors(delta, max_edges)
    return (yield from _fit_neighbors(X, k, init, max_iter, seed, _rmcm, prepare))


def apply_rmcm(
    X: ArrayLike, centers: ArrayLike, *, delta: float, max_edges: int = 10_000_000
) -> Steps:
    """The rough memberships of X for the fixed ``centers`` (``ubukit.apply.rmcm``).

    The neighborhoods are those within X, so the memberships of a point
    depend on the points given with it: X given whole and X given in parts
    differ, and a point given alone gets the hard assignment of k-means.
    """
    prepare = _prepare_neighbors(delta, max_edges)
    return (yield from _applied(X, centers, _rmcm, prepare))


def rmcm2(
    X: ArrayLike,
    k: int,
    *,
    delta: float,
    init: Init = "k-means++",
    max_iter: int | None = 300,
    max_edges: int = 10_000_000,
    seed: int | None = None,
) -> Steps:
    """Objective function-based rough membership c-means (RMCM2).

    Each point votes for the center minimizing the weighted squared distances
    of all points whose neighborhoods contain it. The vote from each of those
    points has weight one over its neighborhood size. Memberships average the
    winning indicators over the inclusive delta-neighborhood, as in RMCM.

    Args:
        delta: neighborhood radius (Euclidean, inclusive), required by name.
        max_edges: refuse graphs with more directed edges than this.
    """
    prepare = _prepare_neighbors(delta, max_edges)
    return (yield from _fit_neighbors(X, k, init, max_iter, seed, _rmcm2, prepare))


def apply_rmcm2(
    X: ArrayLike, centers: ArrayLike, *, delta: float, max_edges: int = 10_000_000
) -> Steps:
    """Assign X to fixed centers with RMCM2, using neighborhoods within X."""
    prepare = _prepare_neighbors(delta, max_edges)
    return (yield from _applied(X, centers, _rmcm2, prepare))


def _fit_neighbors(
    X: ArrayLike,
    k: int,
    init: Init,
    max_iter: int | None,
    seed: int | None,
    assign: Assign,
    prepare: Callable[..., Data],
) -> Steps:
    max_iter = check_max_iter(max_iter)
    data, V = start(X, k, init, seed, prepare)
    return iterate(
        data, V, lloyd(assign), stopping=Tolerance(0.0, max_iter), view=_soft, prepare=prepare
    )


def _prepare_neighbors(delta: float, max_edges: int) -> Callable[..., Data]:
    """Build the normalized graph once per data set, including replacement data."""
    delta = check_float(delta, "delta", 0.0)
    max_edges = check_int(max_edges, "max_edges", 1)

    def prepare(rows, n_features=None):
        data = as_data(rows, n_features)
        P = _neighborhood(data.X, delta, max_edges)
        return _Neighbors(X=data.X, mean=data.mean, xx=data.xx, radius=data.radius, P=P)

    return prepare


def _votes(P: sparse.csr_matrix, labels: np.ndarray, k: int) -> sparse.csr_matrix:
    """Average one-hot votes over the outgoing neighbors of each point."""
    n = len(labels)
    H = sparse.csr_matrix((np.ones(n), labels, np.arange(n + 1)), shape=(n, k))
    return P @ H


def _rscm(data, D):
    R = _votes(data.P, D.argmin(axis=1), D.shape[1])
    # Each positive entry represents one distinct cluster. Every row includes itself.
    counts = np.diff(R.indptr)
    R.data[:] = np.repeat(1.0 / counts, counts)
    return R.toarray(), None


def _rmcm(data, D):
    return _votes(data.P, D.argmin(axis=1), D.shape[1]).toarray(), None


def _rmcm2(data, D):
    # J = <P H, D> = <H, P.T D>. A vote at j affects every i with P[i, j] > 0.
    costs = data.P.T @ D
    labels = costs.argmin(axis=1)
    value = costs[np.arange(len(labels)), labels].sum()
    return _votes(data.P, labels, D.shape[1]).toarray(), float(value)


def _applied(
    X: ArrayLike, centers: ArrayLike, assign: Assign, prepare: Callable[..., Data] = as_data
) -> Steps:
    """A soft or rough clustering applied: one assignment, the centers fixed."""
    data, V, C = start_fixed(X, centers, prepare=prepare)
    step = lloyd(assign, unchanged)
    return (
        yield from iterate(
            data, V, step, stopping=Schedule(1), view=_soft, prepare=prepare, fixed=C
        )
    )


@dataclass(frozen=True, slots=True, eq=False)
class _Neighbors(Data):
    """The data with their row-normalized delta-neighborhood graph P."""

    P: sparse.csr_matrix


def _soft(loop: Loop) -> Result:
    """The view of soft and rough clusterings: memberships are the state."""
    U = loop.state.copy()
    return fitted(loop, U.argmax(axis=1), U)


def _neighborhood(X: np.ndarray, delta: float, max_edges: int) -> sparse.csr_matrix:
    """Row-normalized adjacency of ||x_i - x_j|| <= delta, self loops included."""
    tree = cKDTree(X)
    edges = int(tree.count_neighbors(tree, delta))
    if edges > max_edges:
        raise ValueError(f"delta={delta} gives {edges} edges > max_edges={max_edges}")
    pairs = tree.query_pairs(delta, output_type="ndarray")
    n = len(X)
    i = np.concatenate([np.arange(n), pairs[:, 0], pairs[:, 1]])
    j = np.concatenate([np.arange(n), pairs[:, 1], pairs[:, 0]])
    degree = np.bincount(i, minlength=n)
    return sparse.csr_matrix((1.0 / degree[i], (i, j)), shape=(n, n))
