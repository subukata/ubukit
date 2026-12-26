import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn import metrics as skm
from sklearn.manifold import trustworthiness as sk_trustworthiness

import ubukit as ub


@pytest.mark.parametrize(
    ("n", "ka", "kb"),
    # The last case has clusters large enough that the expected-MI sums are windowed.
    [(10, 2, 3), (200, 5, 7), (1000, 40, 3), (300, 300, 4), (20000, 3, 4)],
)
def test_ari_ami_match_sklearn(n, ka, kb):
    rng = np.random.default_rng(n + ka)
    a, b = rng.integers(0, ka, n), rng.integers(0, kb, n)
    assert ub.ari(a, b) == pytest.approx(skm.adjusted_rand_score(a, b), abs=1e-12)
    for average in ("arithmetic", "geometric", "min", "max"):
        expected = skm.adjusted_mutual_info_score(a, b, average_method=average)
        assert ub.ami(a, b, average=average) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([0, 0, 1, 1], [5, 5, 3, 3]),
        ([0, 0, 0], [1, 1, 1]),
        ([0, 1, 2, 3], [0, 0, 0, 0]),
        ([0, 1, 2, 3], [3, 2, 1, 0]),
        (["x", "y", "y"], ["a", "a", "b"]),
        ([], []),
    ],
)
def test_ari_ami_edge_cases_match_sklearn(a, b):
    assert ub.ari(a, b) == pytest.approx(skm.adjusted_rand_score(a, b))
    assert ub.ami(a, b) == pytest.approx(skm.adjusted_mutual_info_score(a, b), abs=1e-12)


@pytest.mark.parametrize("k", [1, 5, 12])
def test_trustworthiness_and_continuity_match_sklearn(k):
    rng = np.random.default_rng(k)
    X = rng.normal(size=(150, 6))
    Y = X[:, :2] + 0.3 * rng.normal(size=(150, 2))
    assert ub.trustworthiness(X, Y, k) == pytest.approx(sk_trustworthiness(X, Y, n_neighbors=k))
    assert ub.continuity(X, Y, k) == pytest.approx(sk_trustworthiness(Y, X, n_neighbors=k))


def reference_trustworthiness(X, Y, k):
    """Definition with exact (distance, index) ordering."""
    n = len(X)
    dx = ((X[:, None] - X[None]) ** 2).sum(axis=2)
    dy = ((Y[:, None] - Y[None]) ** 2).sum(axis=2)
    np.fill_diagonal(dx, np.inf)
    np.fill_diagonal(dy, np.inf)
    penalty = 0
    for i in range(n):
        rank = np.empty(n, dtype=int)
        rank[np.argsort(dx[i], kind="stable")] = np.arange(1, n + 1)
        neighbors = np.argsort(dy[i], kind="stable")[:k]
        penalty += np.maximum(rank[neighbors] - k, 0).sum()
    return 1 - 2 * penalty / (n * k * (2 * n - 3 * k - 1))


def test_trustworthiness_with_grid_ties():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    X[10:20] = X[10]  # duplicated inputs
    Y = rng.integers(0, 4, size=(120, 2)).astype(float)  # SOM-like grid embedding
    for k in (1, 3, 7, 59):
        assert ub.trustworthiness(X, Y, k) == pytest.approx(reference_trustworthiness(X, Y, k))
        assert ub.continuity(X, Y, k) == pytest.approx(reference_trustworthiness(Y, X, k))


def ties():
    """Duplicated inputs and an integer grid embedding: exact distance ties in both spaces."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 4))
    X[10:20] = X[10]
    return X, rng.integers(0, 4, size=(120, 2)).astype(float)


@pytest.mark.parametrize("metric", [ub.trustworthiness, ub.continuity])
def test_several_k_give_the_values_of_separate_calls_in_their_order(metric):
    X, Y = ties()
    ks = [7, 2, 4]
    values = metric(X, Y, ks)
    assert isinstance(values, np.ndarray)
    np.testing.assert_array_equal(values, [metric(X, Y, k) for k in ks])


@pytest.mark.parametrize("metric", [ub.trustworthiness, ub.continuity])
def test_a_neighborhood_gives_the_values_of_its_points(metric):
    X, Y = ties()
    nX, nY = ub.Neighborhood(X), ub.Neighborhood(Y)
    expected = metric(X, Y, [5, 1, 9])
    for A, B in ((nX, Y), (X, nY), (nX, nY)):
        np.testing.assert_array_equal(metric(A, B, [5, 1, 9]), expected)
    assert metric(nX, Y) == metric(X, Y)


def test_a_neighborhood_keeps_the_distances_it_was_built_with():
    X, Y = ties()
    reference = ub.Neighborhood(X)  # X is float64 already, so it is not copied on input
    expected = ub.trustworthiness(X, Y, 5)
    X[:] = 0.0
    assert ub.trustworthiness(reference, Y, 5) == expected
    assert repr(reference) == "Neighborhood(n=120)"


def test_invalid_arguments():
    X = np.zeros((10, 2))
    with pytest.raises(ValueError):
        ub.trustworthiness(X, X, 5)
    with pytest.raises(ValueError):
        ub.trustworthiness(X, X[:9], 2)
    with pytest.raises(ValueError, match="scale"):
        ub.trustworthiness(X + 1e200, X, 2)
    Z = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(ValueError, match="scale"):
        ub.trustworthiness(Z, Z * 1e-170, 2)
    with pytest.raises(ValueError, match="same number of rows"):
        ub.trustworthiness(ub.Neighborhood(Z), Z[:9], 2)
    with pytest.raises(ValueError, match="non-empty"):
        ub.trustworthiness(Z, Z, [])
    with pytest.raises(ValueError, match="n / 2"):
        ub.continuity(Z, Z, [2, 5])
    with pytest.raises(ValueError, match="k must be an integer"):
        ub.trustworthiness(Z, Z, [2, 2.5])
    with pytest.raises(TypeError):
        ub.fcm(ub.Neighborhood(Z), 2)  # a Neighborhood is not data
    with pytest.raises(ValueError):
        ub.ari([0, 1], [0])
    with pytest.raises(ValueError):
        ub.ami(5, 7)
    with pytest.raises(ValueError):
        ub.ami([0, 1], [0, 1], average="median")
    # NumPy's own error named neither the labels nor the cause.
    with pytest.raises(TypeError, match=r"^labels must be values of one kind"):
        ub.ari([0, None], [0, 1])


@pytest.mark.parametrize(
    "mixed", [[0, "0"], [True, 1], [np.True_, 1], np.array([0, "0"], dtype=object)]
)
@pytest.mark.parametrize("metric", [ub.ari, ub.ami])
def test_a_labeling_holds_values_of_one_kind(metric, mixed):
    # NumPy made [0, "0"] two equal strings and [True, 1] two equal integers,
    # which JavaScript keeps apart: ARI 0 here and 1 there.
    message = r"^labels must be values of one kind: numbers, strings or booleans$"
    with pytest.raises(TypeError, match=message):
        metric(mixed, [0, 1])
    with pytest.raises(TypeError, match=message):
        metric([0, 1], mixed)


def test_labels_of_one_kind_are_taken_as_before():
    assert ub.ari([1, 1.0, 2], ["a", "a", "b"]) == 1.0
    assert ub.ari(np.array([True, True, False]), [np.int64(3), 3, 4]) == 1.0


@pytest.mark.parametrize("prepared", [False, True])
def test_neighborhood_scores_with_ties_and_repeated_counts(prepared):
    X, Y = ties()
    A, B = (ub.Neighborhood(X), ub.Neighborhood(Y)) if prepared else (X, Y)
    ks = [9, 1, 4, 1]
    scores = ub.neighborhood_scores(A, B, ks)
    assert set(scores) == {"trustworthiness", "continuity", "knn_recall", "lcmc"}
    for key, values in scores.items():
        np.testing.assert_array_equal(values, [getattr(ub, key)(X, Y, k) for k in ks])
    for i, k in enumerate(ks):
        # Full rankings by a direct sort with an explicit tie breaker.
        def neighbors(Z, row, k=k):
            order = sorted(
                (j for j in range(len(Z)) if j != row),
                key=lambda j: (sum((Z[row] - Z[j]) ** 2), j),
            )
            return set(order[:k])

        hits = sum(len(neighbors(X, j) & neighbors(Y, j)) for j in range(len(X)))
        expected = hits / (len(X) * k)
        assert scores["knn_recall"][i] == expected
        assert scores["lcmc"][i] == expected - k / (len(X) - 1)
        assert scores["trustworthiness"][i] == reference_trustworthiness(X, Y, k)
        assert scores["continuity"][i] == reference_trustworthiness(Y, X, k)
    assert ub.knn_recall(A, B, len(X) - 1) == 1
    assert ub.lcmc(A, B, len(X) - 1) == 0
    assert ub.neighborhood_scores(A, B) == ub.neighborhood_scores(X, Y, 5)


def test_distance_and_centroid_spearman_match_scipy():
    X, Y = ties()
    p = np.random.default_rng(4).permutation(len(X))
    labels = np.array(list("abcde"))[p % 5]
    expected = spearmanr(pdist(X), pdist(Y)).statistic
    for a, b in ((X, Y), (ub.Neighborhood(X), Y), (X, ub.Neighborhood(Y)), (X[p], Y[p])):
        assert ub.distance_spearman(a, b) == pytest.approx(expected, abs=1e-12)
    cx, cy = (np.array([Z[labels == c].mean(axis=0) for c in "abcde"]) for Z in (X, Y))
    assert ub.centroid_spearman(X, Y, labels) == pytest.approx(
        spearmanr(pdist(cx), pdist(cy)).statistic, abs=1e-12
    )


def reference_demap(X, Y, k):
    # Floyd-Warshall on a dense graph, keeping even the zero edges.
    d = squareform(pdist(X))
    np.fill_diagonal(d, np.inf)
    graph = np.full_like(d, np.inf)
    for i, row in enumerate(d):
        for j in np.argsort(row, kind="stable")[:k]:
            graph[i, j] = graph[j, i] = row[j]
    np.fill_diagonal(graph, 0)
    for i in range(len(X)):
        graph = np.minimum(graph, graph[:, i, None] + graph[None, i, :])
    paths = graph[np.triu_indices(len(X), 1)]
    ok = np.isfinite(paths)
    return spearmanr(paths[ok], pdist(Y)[ok]).statistic


@pytest.mark.parametrize("k", [1, 2, 4, 7])
def test_demap_uses_euclidean_edges_and_reachable_pairs(k):
    X = np.array([[0, 0], [0, 0], [1, 0], [2, 1], [3, 1], [20, 20], [21, 20], [24, 21]])
    Y = np.array([[0], [1], [5], [7], [10], [2], [5], [6]])
    expected = reference_demap(X, Y, k)
    for a, b in ((X, Y), (ub.Neighborhood(X), Y), (X, ub.Neighborhood(Y))):
        assert ub.demap(a, b, k) == pytest.approx(expected, abs=1e-12)


def test_prepared_spaces_only_compute_each_piece_when_needed(monkeypatch):
    from ubukit import _metrics as metrics

    X, Y = ties()
    a, b = ub.Neighborhood(X), ub.Neighborhood(Y)
    old_x, old_y = X.copy(), Y.copy()
    X.fill(0)
    Y.fill(0)
    assert a._neighbors is None and a._ranks is None and a._geodesic is None
    expected = ub.neighborhood_scores(old_x, old_y, 4)
    expected_rho = ub.distance_spearman(old_x, old_y)
    expected_geo = ub.demap(old_x, old_y, 10)
    other_geo = ub.demap(old_x, old_y, 3)
    ub.neighborhood_scores(a, b, [10, 3])
    assert a._ranks is None and a._geodesic is None
    assert ub.distance_spearman(a, b) == expected_rho
    assert ub.demap(a, b) == expected_geo

    def unexpected(*args, **kwargs):
        pytest.fail("recomputed a prepared quantity")

    with monkeypatch.context() as patch:
        for fn in ("_nearest", "cdist", "pdist", "_midranks", "dijkstra"):
            patch.setattr(metrics, fn, unexpected)
        assert ub.neighborhood_scores(a, b, 4) == expected
        assert ub.lcmc(a, b, 4) == expected["lcmc"]
        assert ub.distance_spearman(a, b) == expected_rho
        assert ub.demap(a, b) == expected_geo
    assert ub.demap(a, b, 3) == other_geo
    assert a._geodesic[0] == 3
    assert ub.demap(a, b, 10) == expected_geo


def test_one_pass_for_a_group_of_local_scores(monkeypatch):
    from ubukit import _metrics as metrics

    X, Y = ties()
    rows = []
    original = metrics.cdist

    def tracked(block, points, metric):
        rows.append(len(block))
        return original(block, points, metric)

    monkeypatch.setattr(metrics, "cdist", tracked)
    ub.neighborhood_scores(X, Y, [7, 2, 7, 3])
    assert sum(rows) == 2 * len(X)


def test_embedding_score_input_errors():
    X, Y = ties()
    for metric in (ub.knn_recall, ub.lcmc, ub.neighborhood_scores, ub.demap):
        for k in (0, 1.5, True, len(X), []):
            with pytest.raises(ValueError):
                metric(X, Y, k)
        with pytest.raises(ValueError, match="same number"):
            metric(X, Y[:-1], 2)
    with pytest.raises(ValueError, match="n / 2"):
        ub.neighborhood_scores(X, Y, len(X) // 2)
    with pytest.raises(ValueError, match="integer"):
        ub.demap(X, Y, [2])
    with pytest.raises(ValueError, match="same number"):
        ub.distance_spearman(X, Y[:-1])
    with pytest.raises(ValueError, match="one label"):
        ub.centroid_spearman(X, Y, [1, 2])
    with pytest.raises(ValueError, match="three classes"):
        ub.centroid_spearman(X, Y, np.arange(len(X)) % 2)
    with pytest.raises(TypeError, match="one kind"):
        ub.centroid_spearman(X, Y, [0, "a"] * (len(X) // 2))
    for metric in (ub.distance_spearman, ub.demap):
        with pytest.raises(ValueError, match="distinct"):
            metric(X, np.zeros_like(Y))
    with pytest.raises(ValueError, match="distinct"):
        ub.demap([[0], [1], [10], [11]], [[0], [2], [3], [6]], 1)
