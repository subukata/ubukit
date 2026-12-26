"""External agreement and local and global embedding quality."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from numbers import Real
from types import ModuleType
from typing import Any, Literal, TypedDict, overload

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import gammaln

from ._core import Engine, as_matrix, check_int, is_boolean, numba_kernels

type Average = Literal["arithmetic", "geometric", "min", "max"]

_AVERAGES: dict[str, Callable[[float, float], float]] = {
    "arithmetic": lambda a, b: (a + b) / 2,
    "geometric": lambda a, b: np.sqrt(a * b),
    "min": min,
    "max": max,
}


def ari(labels_true: ArrayLike, labels_pred: ArrayLike) -> float:
    """Adjusted Rand index (Hubert & Arabie, 1985)."""
    n, a, b, _, _, nij = _contingency(labels_true, labels_pred)
    # Exact integer pair counts: same/same, diff/same, same/diff, diff/diff.
    sa, sb, s = int(a @ a), int(b @ b), int(nij @ nij)
    tp, fp, fn = s - n, sb - s, sa - s
    tn = n * n - sa - sb + s
    # This expression and its fn = fp = 0 case follow scikit-learn (BSD-3-Clause;
    # see THIRD_PARTY_NOTICES.txt).
    if fp == 0 and fn == 0:
        return 1.0
    return 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))


def ami(
    labels_true: ArrayLike,
    labels_pred: ArrayLike,
    *,
    average: Average = "arithmetic",
    engine: Engine = "numpy",
) -> float:
    """Adjusted mutual information (Vinh, Epps & Bailey, 2010).

    ``average`` normalizes by the arithmetic, geometric, min or max of the
    two label entropies. ``engine="numba"`` computes the expected mutual
    information, the costly part, in parallel compiled loops.
    """
    if average not in _AVERAGES:
        raise ValueError(f"average must be one of {sorted(_AVERAGES)}")
    kernels = numba_kernels(engine)
    n, a, b, rows, cols, nij = _contingency(labels_true, labels_pred)
    # The single-cluster case and the signed epsilon below follow scikit-learn
    # (BSD-3-Clause; see THIRD_PARTY_NOTICES.txt).
    if len(a) == len(b) <= 1:
        return 1.0
    mi = float(np.sum(nij / n * (np.log(nij) + np.log(n) - np.log(a[rows]) - np.log(b[cols]))))
    emi = _expected_mutual_information(n, a, b, kernels)
    denominator = _AVERAGES[average](_entropy(a, n), _entropy(b, n)) - emi
    eps = float(np.finfo(np.float64).eps)
    denominator = min(denominator, -eps) if denominator < 0 else max(denominator, eps)
    return (mi - emi) / denominator


class Neighborhood:
    """A snapshot for scoring multiple embeddings or using several metrics.

    Stores the squared distances in 8 N² bytes. On demand it also retains
    the largest requested neighbor list, the ranks of pairwise distances
    and the geodesic ranks for just the last DEMaP k. Pass raw points for
    one-off calls to avoid retaining this work.
    """

    __slots__ = ("_distances", "_geodesic", "_neighbors", "_ranks")

    def __init__(self, X: ArrayLike) -> None:
        X = as_matrix(X)
        distances = cdist(X, X, "sqeuclidean")
        np.fill_diagonal(distances, np.inf)  # a point is not its own neighbor
        distances.flags.writeable = False
        self._distances = distances
        self._neighbors: np.ndarray | None = None
        self._ranks: np.ndarray | None = None
        self._geodesic: tuple[int, np.ndarray | None, np.ndarray] | None = None

    def __repr__(self) -> str:
        return f"Neighborhood(n={len(self._distances)})"

    def _nearest(self, k: int) -> np.ndarray:
        nearest = self._neighbors
        if nearest is None or nearest.shape[1] < k:
            n = len(self._distances)
            nearest = np.empty((n, k), dtype=np.int32)
            for rows in _blocks(n, 8):
                nearest[rows] = _nearest(self._distances[rows], k)
            nearest.flags.writeable = False
            self._neighbors = nearest
        return nearest[:, :k]


type _Points = ArrayLike | Neighborhood
type _Space = np.ndarray | Neighborhood


class _Scores[T](TypedDict):
    trustworthiness: T
    continuity: T
    knn_recall: T
    lcmc: T


@overload
def trustworthiness(X: _Points, Y: _Points, k: int = 5, *, engine: Engine = ...) -> float: ...
@overload
def trustworthiness(
    X: _Points,
    Y: _Points,
    k: Sequence[int],
    *,
    engine: Engine = ...,
) -> np.ndarray: ...
def trustworthiness(
    X: _Points,
    Y: _Points,
    k: int | Sequence[int] = 5,
    *,
    engine: Engine = "numpy",
) -> float | np.ndarray:
    """Trustworthiness of embedding Y of X (Venna & Kaski, 2001).

    Penalizes points that are among the k nearest neighbors in Y but not in X,
    by their rank in X. Distances are computed from direct differences, so
    exact ties (e.g. SOM grid coordinates) stay exact and are ordered by index.
    ``k`` may be a sequence, giving an array with one value per entry, in its
    order, for the work of the largest. X or Y may be a ``Neighborhood`` of
    the points, whose distances are then not computed again.
    ``engine="numba"`` computes the same penalties in parallel compiled loops.
    """
    return _local(X, Y, k, "trustworthiness", engine)


@overload
def continuity(X: _Points, Y: _Points, k: int = 5, *, engine: Engine = ...) -> float: ...
@overload
def continuity(
    X: _Points,
    Y: _Points,
    k: Sequence[int],
    *,
    engine: Engine = ...,
) -> np.ndarray: ...
def continuity(
    X: _Points,
    Y: _Points,
    k: int | Sequence[int] = 5,
    *,
    engine: Engine = "numpy",
) -> float | np.ndarray:
    """Continuity of embedding Y of X: trustworthiness with the roles swapped."""
    return _local(Y, X, k, "trustworthiness", engine)


@overload
def knn_recall(X: _Points, Y: _Points, k: int = 5) -> float: ...
@overload
def knn_recall(X: _Points, Y: _Points, k: Sequence[int]) -> np.ndarray: ...
def knn_recall(X: _Points, Y: _Points, k: int | Sequence[int] = 5) -> float | np.ndarray:
    """Mean fraction of the k nearest neighbors in X retained in Y.

    An integer k returns a scalar, a sequence one value per k in order.
    Each k must satisfy 1 <= k < N. Ties are ordered by sample index.
    """
    return _local(X, Y, k, "knn_recall")


@overload
def lcmc(X: _Points, Y: _Points, k: int = 5) -> float: ...
@overload
def lcmc(X: _Points, Y: _Points, k: Sequence[int]) -> np.ndarray: ...
def lcmc(X: _Points, Y: _Points, k: int | Sequence[int] = 5) -> float | np.ndarray:
    """Local continuity meta-criterion, k-NN recall minus k / (N - 1).

    An integer k returns a scalar, a sequence one value per k in order.
    Each k must satisfy 1 <= k < N. Ties are ordered by sample index.
    """
    return _local(X, Y, k, "lcmc")


@overload
def neighborhood_scores(X: _Points, Y: _Points, k: int = 5) -> _Scores[float]: ...
@overload
def neighborhood_scores(X: _Points, Y: _Points, k: Sequence[int]) -> _Scores[np.ndarray]: ...
def neighborhood_scores(
    X: _Points, Y: _Points, k: int | Sequence[int] = 5
) -> _Scores[float] | _Scores[np.ndarray]:
    """Trustworthiness, continuity, k-NN recall and LCMC in one pass.

    Returns a dictionary keyed by the four function names. Each value is
    a scalar for an integer k or an array in the supplied order for a
    sequence. Each k must satisfy 1 <= k < N / 2.
    """
    return _local(X, Y, k, "all")


def _space(Z: _Points, name: str) -> _Space:
    return Z if isinstance(Z, Neighborhood) else as_matrix(Z, name)


def _size(A: _Space) -> int:
    return len(A._distances) if isinstance(A, Neighborhood) else len(A)


def _pair(X: _Points, Y: _Points) -> tuple[_Space, _Space, int]:
    A, B = _space(X, "X"), _space(Y, "Y")
    n = _size(A)
    if _size(B) != n:
        raise ValueError("X and Y must have the same number of rows")
    return A, B, n


def _neighbor_counts(k: Any, n: int, penalize: bool) -> list[int]:
    """One count or a non-empty sequence, with the stricter limit for rank penalties."""
    ks = [check_int(q, "k", 1) for q in ([k] if np.ndim(k) == 0 else list(k))]
    if not ks:
        raise ValueError("k must be an integer or a non-empty sequence of integers")
    if penalize and 2 * max(ks) >= n:
        raise ValueError("k must satisfy 1 <= k < n / 2")
    if max(ks) >= n:
        raise ValueError("k must satisfy 1 <= k < n")
    return ks


def _local(X: _Points, Y: _Points, k: Any, metric: str, engine: Engine = "numpy") -> Any:
    kernels = numba_kernels(engine)
    A, B, n = _pair(X, Y)
    penalize = metric in ("trustworthiness", "all")
    ks = _neighbor_counts(k, n, penalize)
    unique, inverse = np.unique(ks, return_inverse=True)
    counts = unique.tolist()
    top = counts[-1]

    def result(values: list[float]) -> float | np.ndarray:
        return values[0] if np.ndim(k) == 0 else np.array(values)[inverse]

    def score(penalties: Sequence[int]) -> float | np.ndarray:
        return result(
            [
                1.0 - 2.0 * int(penalty) / (n * q * (2.0 * n - 3.0 * q - 1.0))
                for penalty, q in zip(penalties, counts, strict=True)
            ]
        )

    # The compiled path is for a single direction (continuity swaps the inputs).
    if kernels:
        penalties = kernels.trustworthiness_penalties(
            A._distances if isinstance(A, Neighborhood) else A,
            isinstance(A, Neighborhood),
            B._nearest(top) if isinstance(B, Neighborhood) else B,
            isinstance(B, Neighborhood),
            np.array(counts, np.int64),
        )
        return score(penalties.sum(axis=0).tolist())

    both = metric == "all"
    trust = [0] * len(counts)
    cont = [0] * len(counts)
    hits = np.zeros(top + 1, dtype=np.int64)
    index = np.arange(n)
    ax = A._nearest(top) if isinstance(A, Neighborhood) and (both or not penalize) else None
    by = B._nearest(top) if isinstance(B, Neighborhood) else None
    for rows in _blocks(n, 8):
        da = _rows(A, rows)
        db = _rows(B, rows)
        ny = by[rows] if by is not None else _nearest(db, top)
        if penalize:
            rank = _ranks_in(da, ny, index)
            _add_penalties(trust, rank, counts)
            if not both:
                continue
        nx = ax[rows] if ax is not None else _nearest(da, top)
        if both:
            # A pair first contributes at max(rank in X, rank in Y).
            _add_penalties(cont, _ranks_in(db, nx, index), counts)
            first = np.maximum(rank, index[:top] + 1)
        else:
            # Only the two short neighbor lists are needed. Equal indices
            # sort next to each other, the X position before the Y position.
            ids = np.concatenate((nx, ny), axis=1)
            order = np.argsort(ids, axis=1, kind="stable")
            ordered = np.take_along_axis(ids, order, axis=1)
            matches = ordered[:, :-1] == ordered[:, 1:]
            first = np.maximum(order[:, :-1][matches], order[:, 1:][matches] - top) + 1
        hits += np.bincount(first.ravel(), minlength=top + 1)[: top + 1]

    if metric == "trustworthiness":
        return score(trust)
    overlap = hits.cumsum()
    recall = [int(overlap[q]) / (n * q) for q in counts]
    if metric == "knn_recall":
        return result(recall)
    adjusted = result([r - q / (n - 1) for r, q in zip(recall, counts, strict=True)])
    if metric == "lcmc":
        return adjusted
    return dict(
        trustworthiness=score(trust),
        continuity=score(cont),
        knn_recall=result(recall),
        lcmc=adjusted,
    )


def _blocks(n: int, width: int) -> Iterator[slice]:
    block = max(1, (1 << 22) // (n * width))
    for start in range(0, n, block):
        yield slice(start, min(start + block, n))


def _rows(A: _Space, rows: slice) -> np.ndarray:
    """Squared distances from the given rows to every row, inf at the row itself."""
    if isinstance(A, Neighborhood):
        return A._distances[rows]
    d = cdist(A[rows], A, "sqeuclidean")
    d[np.arange(len(d)), np.arange(rows.start, rows.stop)] = np.inf
    return d


def _ranks_in(d: np.ndarray, neighbors: np.ndarray, index: np.ndarray) -> np.ndarray:
    """1-based ranks under (distance, index), shared by all requested k."""
    # Search one sorted row for all targets. A value sort avoids moving
    # indices and the block no longer needs a (rows, k, n) comparison.
    target = np.take_along_axis(d, neighbors, axis=1)
    values = np.sort(d, axis=1)
    before = np.empty(neighbors.shape, dtype=np.intp)
    for i in range(len(d)):
        before[i] = values[i].searchsorted(target[i])
    # Only tied targets need the index order. The excluded point at inf
    # guarantees a successor even for the largest finite distance.
    tied = (np.take_along_axis(values, before + 1, axis=1) == target).any(axis=1)
    if tied.any():
        order = np.argsort(d[tied], axis=1, kind="stable")
        position = np.empty_like(order)
        np.put_along_axis(position, order, index, axis=1)
        before[tied] = np.take_along_axis(position, neighbors[tied], axis=1)
    return before + 1


def _add_penalties(penalty: list[int], rank: np.ndarray, counts: list[int]) -> None:
    for q, k in enumerate(counts):
        penalty[q] += int(np.maximum(rank[:, :k] - k, 0).sum())


def _nearest(d: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the k smallest entries per row, in (value, index) order."""
    kth = np.partition(d, k - 1, axis=1)[:, k - 1 : k]
    chosen = d <= kth
    excess = chosen.sum(axis=1) - k
    if excess.any():
        # Drop excess boundary ties from the right, retaining the lowest indices.
        tied = d == kth
        from_right = np.cumsum(tied[:, ::-1], axis=1)[:, ::-1]
        chosen &= ~(tied & (from_right <= excess[:, None]))
    columns = np.flatnonzero(chosen).reshape(len(d), k) % d.shape[1]
    order = np.argsort(np.take_along_axis(d, columns, axis=1), axis=1, kind="stable")
    return np.take_along_axis(columns, order, axis=1)


def _midranks(values: np.ndarray) -> np.ndarray:
    """Centered average ranks. A tied group [lo, hi) has centered rank (lo+hi-n)/2."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    edges = np.flatnonzero(sorted_values[:-1] != sorted_values[1:]) + 1
    if not edges.size:
        raise ValueError("Spearman correlation requires at least two distinct distances per space")
    bounds = np.r_[0, edges, len(values)]
    ranks = np.empty(len(values))
    ranks[order] = np.repeat((bounds[:-1] + bounds[1:] - len(values)) / 2, np.diff(bounds))
    ranks.flags.writeable = False
    return ranks


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    # A single reduction per product, without large temporary arrays.
    aa = np.einsum("i,i", a, a)
    bb = np.einsum("i,i", b, b)
    return float(np.clip(np.einsum("i,i", a, b) / np.sqrt(aa * bb), -1.0, 1.0))


def _pair_ranks(A: _Space, pairs: np.ndarray | None = None) -> np.ndarray:
    if isinstance(A, Neighborhood) and pairs is None and A._ranks is not None:
        return A._ranks
    # Strict upper triangle. Squaring preserves the order of non-negative distances.
    distances = (
        squareform(A._distances, checks=False)
        if isinstance(A, Neighborhood)
        else pdist(A, "sqeuclidean")
    )
    if pairs is not None:
        # A disconnected graph changes the population and hence the ranks.
        return _midranks(distances[pairs])
    ranks = _midranks(distances)
    if isinstance(A, Neighborhood):
        A._ranks = ranks
    return ranks


def distance_spearman(X: _Points, Y: _Points) -> float:
    """Spearman correlation of Euclidean distances of all unordered pairs in X and Y.

    Ties receive average ranks. A constant distance vector has undefined correlation.
    """
    A, B, _ = _pair(X, Y)
    return _correlation(_pair_ranks(A), _pair_ranks(B))


def centroid_spearman(X: ArrayLike, Y: ArrayLike, labels: ArrayLike) -> float:
    """Spearman correlation of distances between the class means in X and Y.

    Supply the original point matrices and one label per row. At least three
    classes are needed, with nonconstant distances between their means.
    """
    A, B = as_matrix(X), as_matrix(Y, "Y")
    if len(A) != len(B):
        raise ValueError("X and Y must have the same number of rows")
    y = _labels(labels)
    if y.ndim != 1 or len(y) != len(A):
        raise ValueError("labels must be a 1-D array with one label per row")
    if y.dtype.kind not in "biufUS" and not (
        y.dtype.kind == "O" and _kind(y[0]) in (Real, bool, str)
    ):
        raise TypeError("labels must hold numbers, strings or booleans")
    _, ids, counts = np.unique(y, return_inverse=True, return_counts=True)
    if len(counts) < 3:
        raise ValueError("centroid_spearman requires at least three classes")

    def means(Z: np.ndarray) -> np.ndarray:
        sums = np.zeros((len(counts), Z.shape[1]))
        np.add.at(sums, ids, Z)
        return sums / counts[:, None]

    return distance_spearman(means(A), means(B))


def _geodesic_ranks(A: _Space, n: int, k: int) -> tuple[np.ndarray | None, np.ndarray]:
    """Ranks of shortest paths on the undirected union of the k-NN edges."""
    if isinstance(A, Neighborhood):
        saved = A._geodesic
        if saved is not None and saved[0] == k:
            return saved[1], saved[2]
        neighbors = A._nearest(k)
        weights = np.take_along_axis(A._distances, neighbors, axis=1)
    else:
        neighbors = np.empty((n, k), dtype=np.int32)
        weights = np.empty((n, k))
        for rows in _blocks(n, 8):
            d = _rows(A, rows)
            neighbors[rows] = _nearest(d, k)
            weights[rows] = np.take_along_axis(d, neighbors[rows], axis=1)

    # Explicit zero edges connect duplicates. The length of a path is a sum
    # of Euclidean lengths, not squared lengths.
    np.sqrt(weights, out=weights)
    graph = csr_matrix((weights.ravel(), neighbors.ravel(), np.arange(n + 1) * k), shape=(n, n))
    paths = np.empty(n * (n - 1) // 2)
    start = 0
    for rows in _blocks(n, 8):
        block = dijkstra(graph, directed=False, indices=np.arange(rows.start, rows.stop))
        for i, row in enumerate(block, rows.start):
            stop = start + n - i - 1
            paths[start:stop] = row[i + 1 :]
            start = stop
    reachable = np.isfinite(paths)
    pairs = None if reachable.all() else np.flatnonzero(reachable)
    ranks = _midranks(paths if pairs is None else paths[pairs])
    if isinstance(A, Neighborhood):
        A._geodesic = k, pairs, ranks
    return pairs, ranks


def demap(X: _Points, Y: _Points, k: int = 10) -> float:
    """DEMaP (Moon et al., 2019), using X as the reference manifold.

    Compare shortest-path distances on the undirected Euclidean k-NN graph
    of X with Euclidean distances in Y by Spearman correlation. Only distinct
    reachable pairs enter. Use a single k in [1, N).
    """
    A, B, n = _pair(X, Y)
    pairs, ranks = _geodesic_ranks(A, n, check_int(k, "k", 1, n - 1))
    return _correlation(ranks, _pair_ranks(B, pairs))


def _contingency(labels_true, labels_pred):
    """Return n, row sums, column sums and the nonzero cells (row, col, count)."""
    t, p = _labels(labels_true), _labels(labels_pred)
    if t.ndim != 1 or p.ndim != 1 or len(t) != len(p):
        raise ValueError("labels must be 1-D arrays of equal length")
    try:
        u = np.unique(t, return_inverse=True)[1]
        v = np.unique(p, return_inverse=True)[1]
    except TypeError as error:  # NumPy sorts the labels; [0, None] does not sort
        raise TypeError("labels must be values of one kind that sort, such as integers") from error
    a, b = np.bincount(u), np.bincount(v)
    kb = max(len(b), 1)
    cells, nij = np.unique(u * kb + v, return_counts=True)
    return len(t), a, b, cells // kb, cells % kb, nij


def _labels(labels: ArrayLike) -> np.ndarray:
    """The labels as an array, refusing values of mixed kinds, which NumPy would
    make one kind: [0, "0"] two equal strings and [True, 1] two equal integers,
    which JavaScript keeps apart."""
    if not isinstance(labels, np.ndarray) or labels.dtype == object:
        kinds = {_kind(v) for v in np.asarray(labels, dtype=object).ravel()}
        if len(kinds) > 1:
            raise TypeError("labels must be values of one kind: numbers, strings or booleans")
    return np.asarray(labels)


def _kind(value: Any) -> object:
    if is_boolean(value):
        return bool
    if isinstance(value, Real):
        return Real
    return str if isinstance(value, str) else type(value)


def _entropy(counts: np.ndarray, n: int) -> float:
    p = counts / n
    return float(-np.sum(p * np.log(p)))


def _expected_mutual_information(
    n: int, a: np.ndarray, b: np.ndarray, kernels: ModuleType | None = None
) -> float:
    """E[MI] under the hypergeometric model, grouped by distinct marginal sizes.

    Each sum runs over n_ij within sqrt(35 min(x, y)) of its mean x y / n;
    by Hoeffding's inequality the hypergeometric mass outside is below
    2 exp(-70), so the result equals the full sum to rounding.
    """
    av, ac = np.unique(a, return_counts=True)
    bv, bc = np.unique(b, return_counts=True)
    lf = gammaln(np.arange(n + 1) + 1.0)  # log t! for t = 0..n, looked up below
    if kernels:
        return float(kernels.expected_mi_terms(n, av, ac, bv, bc, lf).sum())
    emi = 0.0
    for x, cx in zip(av.tolist(), ac.tolist(), strict=True):
        # The windows of x with every size y, flattened into one array of n_ij.
        mean, width = x * bv / n, np.sqrt(35 * np.minimum(x, bv))
        low = np.maximum(np.maximum(1, x + bv - n), np.ceil(mean - width)).astype(np.intp)
        high = np.minimum(np.minimum(x, bv), np.floor(mean + width)).astype(np.intp)
        size = np.maximum(high - low + 1, 0)
        pair = np.repeat(np.arange(len(bv)), size)
        nij = low[pair] + np.arange(len(pair)) - np.repeat(np.cumsum(size) - size, size)
        y = bv[pair]
        log_p = (
            lf[x]
            + lf[y]
            + lf[n - x]
            + lf[n - y]
            - lf[n]
            - lf[nij]
            - lf[x - nij]
            - lf[y - nij]
            - lf[n - x - y + nij]
        )
        terms = nij / n * np.log(n * nij / (x * y)) * np.exp(log_p)
        emi += cx * float(np.bincount(pair, terms, minlength=len(bv)) @ bc)
    return emi
