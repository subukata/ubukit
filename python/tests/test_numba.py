"""engine="numba": the compiled kernels give the results of the NumPy reference."""

import sys

import numpy as np
import pytest

import ubukit as ub


@pytest.fixture
def numba():
    return pytest.importorskip("numba")


def grid_ties(seed):
    """Duplicated inputs and a SOM-like integer embedding: many exact distance ties."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(150, 6))
    X[10:20] = X[10]
    return X, rng.integers(0, 4, size=(150, 2)).astype(float)


def distinct_sizes(m):
    """Labels whose clusters have the sizes 1..m, against a permutation of themselves."""
    a = np.repeat(np.arange(m), np.arange(1, m + 1))
    return a, np.random.default_rng(m).permutation(a)


# Default widths; a width whose square underflows (the winner-only limit);
# far-apart ends whose ratio underflows.
WIDTHS = [(None, 0.5), (1e-200, 1e-200), (1e200, 1e-200)]


@pytest.mark.parametrize(("sigma", "sigma_end"), WIDTHS)
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("grid", [(4, 5), "coordinates"])
def test_som_kernel_reproduces_the_reference(numba, blobs, shuffle, grid, sigma, sigma_end):
    X, _ = blobs
    if grid == "coordinates":
        grid = np.random.default_rng(0).uniform(size=(7, 3))
    options = {"epochs": 3, "seed": 4, "shuffle": shuffle, "sigma": sigma, "sigma_end": sigma_end}
    ref = ub.som(X, grid, **options)
    new = ub.som(X, grid, engine="numba", **options)
    np.testing.assert_allclose(new.centers, ref.centers, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(new.labels, ref.labels)
    assert new.stop_reason == ref.stop_reason == "schedule"
    np.testing.assert_array_equal(new.unit_coordinates, ref.unit_coordinates)


def kmeans_data(name):
    """Data for k-means: (X, k, options) with ties, one feature, many chunks or many features."""
    rng = np.random.default_rng(len(name))
    if name == "coincident centers":  # equal distances to two centers: ties to the lower
        X = rng.normal(size=(200, 3))
        return X, 4, {"init": np.vstack([X[:2], X[:2]]), "max_iter": 5}
    if name == "duplicate points":
        return grid_ties(1)[0], 5, {"seed": 2}
    if name == "one feature":
        return rng.normal(size=(300, 1)), 3, {"seed": 0}
    if name == "many chunks":  # rows in several parallel tasks of 256
        return rng.normal(size=(3000, 5)) + rng.integers(0, 4, (3000, 1)) * 3.0, 20, {"seed": 1}
    return rng.normal(size=(200, 300)), 8, {"seed": 3}  # many features


def assert_same_kmeans(new, ref):
    """The same labels and iterations; centers and history to rounding (BLAS against loops)."""
    np.testing.assert_array_equal(new.labels, ref.labels)
    assert (new.n_iter, new.stop_reason) == (ref.n_iter, ref.stop_reason)
    np.testing.assert_allclose(new.centers, ref.centers, rtol=0, atol=1e-12)
    np.testing.assert_allclose(new.history, ref.history, rtol=1e-12, atol=0)


@pytest.mark.parametrize("k", [1, 3, 12])
def test_kmeans_kernel_reproduces_the_reference_on_blobs(numba, blobs, k):
    X, _ = blobs
    assert_same_kmeans(ub.kmeans(X, k, seed=5, engine="numba"), ub.kmeans(X, k, seed=5))


KMEANS_DATA = [
    "coincident centers",
    "duplicate points",
    "one feature",
    "many chunks",
    "many features",
]


@pytest.mark.parametrize("name", KMEANS_DATA)
def test_kmeans_kernel_reproduces_the_reference(numba, name):
    X, k, options = kmeans_data(name)
    assert_same_kmeans(ub.kmeans(X, k, engine="numba", **options), ub.kmeans(X, k, **options))


FUZZY = [
    (ub.fcm, {"m": 2.0}),  # NumPy's fast paths: no power, then a square
    (ub.fcm, {"m": 1.5}),  # a square, then a power
    (ub.fcm, {"m": 3.0}),  # a square root
    (ub.fcm, {"m": 1.2}),
    (ub.fcm, {"m": 40.0}),
    (ub.efcm, {"tau": 0.5}),
    (ub.efcm, {"tau": 1e-300}),  # exponents of -inf: the hard limit
    (ub.rcm, {"alpha": 1.0}),
    (ub.rcm, {"alpha": 1.3}),
    (ub.rcm, {"alpha": 1.1, "beta": 0.5, "p": 2.0}),
    (ub.rcm, {"alpha": 1.2, "beta": 1e-200, "p": 0.5}),
]


@pytest.mark.parametrize(("method", "options"), FUZZY)
@pytest.mark.parametrize("k", [1, 4, 11])
@pytest.mark.parametrize("start", ["k-means++", "on duplicates"])
def test_fuzzy_kernels_reproduce_the_reference(numba, method, options, k, start):
    X = grid_ties(k)[0]
    # Centers started on the duplicated points: zero distances and exact ties.
    init = X[10 : 10 + k].copy() if start == "on duplicates" else start
    options = {"init": init, "seed": 3, "max_iter": 50} | options
    ref, new = method(X, k, **options), method(X, k, engine="numba", **options)
    assert (new.n_iter, new.stop_reason) == (ref.n_iter, ref.stop_reason)
    np.testing.assert_array_equal(new.labels, ref.labels)
    np.testing.assert_allclose(new.membership, ref.membership, rtol=0, atol=1e-12)
    np.testing.assert_allclose(new.centers, ref.centers, rtol=0, atol=1e-12)
    np.testing.assert_allclose(new.history, ref.history, rtol=1e-12, atol=0)


@pytest.mark.parametrize(("lam", "gamma"), [(0.5, 0.0), (0.5, 1.0), (2.0, 50.0), (1e-300, 1.0)])
@pytest.mark.parametrize("grid", [(3, 4), "coordinates"])
def test_som_olp_kernels_reproduce_the_reference(numba, blobs, lam, gamma, grid):
    X, _ = blobs
    if grid == "coordinates":
        grid = np.random.default_rng(1).uniform(-2.0, 3.0, size=(9, 3))
    options = {"lam": lam, "gamma": gamma, "max_iter": 40}
    ref, new = ub.som_olp(X, grid, **options), ub.som_olp(X, grid, engine="numba", **options)
    assert (new.n_iter, new.stop_reason) == (ref.n_iter, ref.stop_reason)
    for field in ("membership", "centers", "embedding"):
        np.testing.assert_allclose(getattr(new, field), getattr(ref, field), rtol=0, atol=1e-12)
    np.testing.assert_allclose(new.history, ref.history, rtol=1e-12, atol=0)


def test_efcm_kernel_keeps_the_overflow_error(numba, blobs):
    X, _ = blobs
    with pytest.raises(ValueError, match="tau"):
        ub.efcm(X, 3, tau=1e306, seed=0, engine="numba")


@pytest.mark.parametrize("k", [1, 5, 12])
def test_trustworthiness_kernel_reproduces_the_reference(numba, k):
    X, Y = grid_ties(k)
    for metric in (ub.trustworthiness, ub.continuity):
        assert metric(X, Y, k, engine="numba") == metric(X, Y, k)


def test_trustworthiness_kernel_takes_neighborhoods_and_several_k(numba):
    X, Y = grid_ties(3)
    ks = [12, 1, 5]
    for metric in (ub.trustworthiness, ub.continuity):
        expected = metric(X, Y, ks)
        for A, B in ((X, Y), (ub.Neighborhood(X), Y), (X, ub.Neighborhood(Y))):
            np.testing.assert_array_equal(metric(A, B, ks, engine="numba"), expected)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (np.arange(50) % 4, np.arange(50) % 3),
        # Clusters large enough that the expected-MI sums are windowed.
        tuple(np.random.default_rng(1).integers(0, k, 20000) for k in (3, 4)),
        distinct_sizes(60),
    ],
)
def test_ami_kernel_reproduces_the_reference(numba, a, b):
    for average in ("arithmetic", "geometric", "min", "max"):
        expected = ub.ami(a, b, average=average)
        assert ub.ami(a, b, average=average, engine="numba") == pytest.approx(expected, abs=1e-12)


def test_parallel_kernels_do_not_depend_on_the_thread_count(numba):
    X, Y = grid_ties(0)
    a, b = distinct_sizes(60)
    Z, k, options = kmeans_data("many chunks")

    def results():
        r = ub.kmeans(Z, k, engine="numba", **options)
        return (
            ub.trustworthiness(X, Y, 5, engine="numba"),
            ub.ami(a, b, engine="numba"),
            r.centers.tobytes(),
            r.labels.tobytes(),
        )

    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = results()
    finally:
        numba.set_num_threads(threads)
    assert results() == one


@pytest.mark.parametrize(
    "call",
    [
        lambda X: ub.som(X, (3, 3), engine="fast"),
        lambda X: ub.kmeans(X, 3, engine="numpy "),
        lambda X: ub.fcm(X, 3, engine="numba "),
        lambda X: ub.rcm(X, 3, engine=True),
        lambda X: ub.som_olp(X, (2, 2), lam=1.0, gamma=1.0, engine="Numba"),
        lambda X: ub.ami([0, 1], [0, 1], engine="cython"),
        lambda X: ub.continuity(X, X, 2, engine=None),
    ],
)
def test_engine_is_checked(blobs, call):
    X, _ = blobs
    with pytest.raises(ValueError, match="engine"):
        call(X)


def test_without_numba_the_error_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "numba", None)  # makes "import numba" fail
    monkeypatch.delitem(sys.modules, "ubukit._numba", raising=False)
    monkeypatch.delattr(ub, "_numba", raising=False)
    with pytest.raises(ImportError, match=r"pip install 'ubukit\[numba\]'"):
        ub.ami([0, 1], [0, 1], engine="numba")
