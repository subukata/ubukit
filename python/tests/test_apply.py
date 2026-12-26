"""ubukit.apply: trained prototypes applied to new data, the prototypes fixed."""

import pickle
import tracemalloc

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.special import softmax

import ubukit as ub
from ubukit import _som

CENTERS = np.array([[1.0, 1.0], [4.0, 1.0], [1.0, 4.0]])
CLUSTERINGS = {
    "kmeans": {},
    "fcm": {"m": 1.5},
    "efcm": {"tau": 0.7},
    "rcm": {"alpha": 1.3, "beta": 0.2, "p": 1.0},
    "rscm": {"delta": 2.5},
    "rmcm": {"delta": 0.8},
    "rmcm2": {"delta": 0.8},
}


@pytest.mark.parametrize("name", CLUSTERINGS)
def test_a_clustering_applied_assigns_as_its_training_does(blobs, name):
    # The first iteration of training from the same centers assigns the same
    # memberships and labels with the same objective; applying never moves
    # the centers.
    X, _ = blobs
    options = CLUSTERINGS[name]
    applied = getattr(ub.apply, name)(X, CENTERS, **options)
    first = getattr(ub, name)(X, 3, init=CENTERS, max_iter=1, **options)
    np.testing.assert_array_equal(applied.labels, first.labels)
    if first.membership is None:
        assert applied.membership is None
    else:
        np.testing.assert_array_equal(applied.membership, first.membership)
    np.testing.assert_allclose(applied.history, first.history, rtol=1e-12)
    np.testing.assert_array_equal(applied.centers, CENTERS)
    assert (applied.n_iter, applied.stop_reason) == (1, "schedule")
    assert applied.embedding is None and applied.unit_coordinates is None


@pytest.mark.parametrize(
    ("name", "missing"),
    [
        ("fcm", "m"),
        ("efcm", "tau"),
        ("rcm", "alpha"),
        ("rcm", "beta"),
        ("rcm", "p"),
        ("rscm", "delta"),
        ("rmcm", "delta"),
        ("rmcm2", "delta"),
    ],
)
def test_the_parameters_of_the_model_are_required(blobs, name, missing):
    # They had defaults, which assigned silently under other parameters than
    # the training's: FCM prototypes trained with m=1.3 and applied with the
    # default m=2.0 gave memberships 0.35 apart.
    X, _ = blobs
    options = {k: v for k, v in CLUSTERINGS[name].items() if k != missing}
    for function in (getattr(ub.apply, name), getattr(ub.steps.apply, name)):
        with pytest.raises(TypeError, match=f"'{missing}'"):
            function(X, CENTERS, **options)


def test_kmeans_applied_keeps_the_direct_residual_across_blocks():
    # A tie, a short final block and a residual too small for the Gram identity.
    rng = np.random.default_rng(12)
    centers = rng.normal(size=(64, 129))
    centers[1] = centers[0]
    X = centers[np.arange(1031) % len(centers)] + rng.normal(scale=1e-10, size=(1031, 129))
    result = ub.apply.kmeans(X, centers)
    labels = cdist(X, centers, "sqeuclidean").argmin(axis=1)
    np.testing.assert_array_equal(result.labels, labels)
    mean = X.mean(axis=0)
    residual = (X - mean) - (centers - mean)[labels]
    expected = np.einsum("ij,ij->i", residual, residual).sum()
    assert result.history[0] == expected > 0


def test_applied_kmeans_bounds_the_space_for_residuals():
    X = np.random.default_rng(0).normal(size=(2048, 512))
    tracemalloc.start()
    try:
        ub.apply.kmeans(X, X[:10])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # One centered copy is necessary. A second full gather would exceed this.
    assert peak < 2 * X.nbytes


def test_the_centers_stay_exactly_as_given():
    # Centered on data at 1e10 and restored, the center 0.1 would come back as
    # 0.10000038146972656, and new data sent to the run would add up such changes.
    C = np.array([[0.1], [5.0]])
    np.testing.assert_array_equal(ub.apply.fcm([[1e10]], C, m=2.0).centers, C)
    run = ub.steps.apply.som_olp([[1e10]], C, [[0.0], [1.0]], lam=1.0, gamma=1.0, max_iter=None)
    results = [next(run).result()]
    for t in range(2, 5):
        results.append(run.send([[t * 1e10]]).result())
    for r in results:
        np.testing.assert_array_equal(r.centers, C)


@pytest.mark.parametrize("name", ["som", "batch_som"])
def test_a_map_applied_gives_the_best_matching_units(blobs, name):
    X, _ = blobs
    m = ub.batch_som(X, (3, 4), epochs=5)
    r = getattr(ub.apply, name)(X + 0.3, m.centers, m.unit_coordinates)
    np.testing.assert_array_equal(r.labels, cdist(X + 0.3, m.centers, "sqeuclidean").argmin(axis=1))
    np.testing.assert_array_equal(r.embedding, m.unit_coordinates[r.labels])
    np.testing.assert_array_equal(r.unit_coordinates, m.unit_coordinates)
    assert r.membership is None and (r.n_iter, r.stop_reason) == (1, "schedule")
    # The grid may also be given as (rows, cols).
    np.testing.assert_array_equal(getattr(ub.apply, name)(X, m.centers, (3, 4)).labels, m.labels)


def olp_reference(X, W, R, lam, gamma, tol, max_iter):
    """The memberships from the distances alone, then with the latent positions."""
    D = cdist(X, W, "sqeuclidean")
    P = softmax(-D / lam, axis=1)
    for t in range(2, max_iter + 1):
        new = softmax(-(D + gamma * cdist(P @ R, R, "sqeuclidean")) / lam, axis=1)
        done = np.abs(new - P).max() <= tol
        P = new
        if done:
            return P, t
    return P, max_iter


def test_som_olp_applied_iterates_the_memberships_with_the_prototypes_fixed(blobs):
    X, _ = blobs
    m = ub.som_olp(X, (3, 4), lam=0.5, gamma=1.0)
    new = X[::7] + 0.4
    r = ub.apply.som_olp(new, m.centers, m.unit_coordinates, lam=0.5, gamma=1.0)
    P, n = olp_reference(new, m.centers, m.unit_coordinates, 0.5, 1.0, 1e-6, 1000)
    assert (r.n_iter, r.stop_reason) == (n, "tol") and n > 2
    np.testing.assert_allclose(r.membership, P, atol=1e-9)
    np.testing.assert_allclose(r.embedding, P @ m.unit_coordinates, atol=1e-9)
    np.testing.assert_array_equal(r.centers, m.centers)
    # From the second iteration on, the objective at each assignment never increases.
    assert np.all(np.diff(r.history[1:]) <= 1e-9 * np.abs(r.history[1:-1]))
    # One iteration: the memberships of the distances alone, and the limit.
    once = ub.apply.som_olp(new, m.centers, m.unit_coordinates, lam=0.5, gamma=1.0, max_iter=1)
    np.testing.assert_allclose(
        once.membership, softmax(-cdist(new, m.centers, "sqeuclidean") / 0.5, axis=1)
    )
    assert once.stop_reason == "limit"


def test_applied_olp_computes_data_distances_once_per_input(monkeypatch):
    calls = []
    sqdist = _som.sqdist

    def count(X, *args, **kwargs):
        if X.shape[1] == 1:  # data distances, as the grid has two coordinates
            calls.append(len(X))
        return sqdist(X, *args, **kwargs)

    monkeypatch.setattr(_som, "sqdist", count)
    run = ub.steps.apply.som_olp([[0.25]], [[-1], [1]], (1, 2), lam=1, gamma=1)
    first = next(run)
    moved = run.send([[-0.5]])
    again = next(run)
    reset = run.send([[0.5], [0]])
    assert calls == [1, 1, 2]
    # The log odds of unit 1 are 4*x plus 2*p - 1 from the previous position p.
    p = 1 / (1 + np.exp(-1.0))
    for snapshot in (first, moved, again):
        np.testing.assert_allclose(snapshot.result().membership[0, 1], p, rtol=1e-14)
        p = 1 / (1 + np.exp(3 - 2 * p))
    np.testing.assert_allclose(reset.result().membership[:, 1], [1 / (1 + np.exp(-2)), 0.5])


def test_som_olp_applied_places_each_point_on_its_own(blobs):
    # Each point's update depends on it alone; with points away from the
    # midpoints between units and a tight tolerance, applying to part of the
    # points gives their rows of applying to all.
    X, _ = blobs
    m = ub.som_olp(X, (3, 4), lam=0.5, gamma=1.0)
    options = {"lam": 0.5, "gamma": 1.0, "tol": 1e-12}
    whole = ub.apply.som_olp(X, m.centers, m.unit_coordinates, **options)
    part = ub.apply.som_olp(X[:40], m.centers, m.unit_coordinates, **options)
    np.testing.assert_allclose(part.membership, whole.membership[:40], atol=1e-9)


def test_rmcm_applied_depends_on_the_points_given_with_it():
    # The neighborhoods are those within the data given: the point at 4 is
    # all in the first cluster beside another at 4, half in each beside 6,
    # and given alone it gets the hard assignment.
    C = np.array([[0.0], [10.0]])
    np.testing.assert_array_equal(ub.apply.rmcm([[4.0], [4.0]], C, delta=3.0).membership[0], [1, 0])
    np.testing.assert_array_equal(
        ub.apply.rmcm([[4.0], [6.0]], C, delta=3.0).membership[0], [0.5, 0.5]
    )
    np.testing.assert_array_equal(ub.apply.rmcm([[4.0]], C, delta=3.0).membership, [[1, 0]])


def test_rscm_applied_shares_only_among_distinct_neighbor_labels():
    # At 2 all three clusters occur, one of them twice. At 4 only two occur.
    X, C = [[0], [0], [2], [4]], [[0], [2], [4], [10]]
    r = next(ub.steps.apply.rscm(X, C, delta=2)).result()
    np.testing.assert_array_equal(r.membership[2], [1 / 3, 1 / 3, 1 / 3, 0])
    np.testing.assert_array_equal(r.membership[3], [0, 0.5, 0.5, 0])
    np.testing.assert_array_equal(ub.apply.rscm([[4]], C, delta=2).membership, [[0, 0, 1, 0]])


def test_fewer_points_than_centers(blobs):
    r = ub.apply.fcm([[2.0, 1.0]], CENTERS, m=2.0)
    assert r.membership.shape == (1, 3) and r.labels.tolist() == [0]


def test_one_assignment_ends_the_run_and_som_olp_takes_new_rows(blobs):
    X, _ = blobs
    run = ub.steps.apply.fcm(X, CENTERS, m=2.0)
    next(run)
    with pytest.raises(StopIteration) as end:
        run.send(X + 1.0)  # one assignment: new rows need a new application
    assert end.value.value.stop_reason == "schedule"
    m = ub.som_olp(X, (3, 3), lam=0.5, gamma=1.0)
    run = ub.steps.apply.som_olp(X, m.centers, (3, 3), lam=0.5, gamma=1.0, max_iter=None)
    p = next(run)
    while p.result().stop_reason is None:
        p = next(run)
    moved = run.send(X + 0.2).result()  # the same points, moved: the run goes on
    assert moved.n_iter == p.iteration + 1


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (lambda X: ub.apply.fcm(X, np.ones((3, 3)), m=2.0), ValueError, "columns"),
        (lambda X: ub.apply.som(X, np.ones((5, 2)), (2, 2)), ValueError, "4 rows"),
        (lambda X: ub.apply.fcm(X, "k-means++", m=2.0), TypeError, "numbers"),
        (lambda X: ub.apply.fcm(X, CENTERS, m=1.0), ValueError, "^m must"),
        # Arguments are checked before the data, which are invalid too.
        (lambda X: ub.apply.fcm(X * np.nan, CENTERS * np.nan, m=1.0), ValueError, "^m must"),
        (
            lambda X: ub.apply.som_olp(X * np.nan, np.ones((4, 2)), (2, 2), lam=0.0, gamma=1.0),
            ValueError,
            "^lam must",
        ),
        (
            lambda X: ub.apply.som_olp(X, np.ones((4, 2)), (2, 2), lam=0.0, gamma=1.0),
            ValueError,
            "lam",
        ),
        (lambda X: ub.apply.fcm(X, CENTERS, m=2.0, max_iter=3), TypeError, "max_iter"),
        (lambda X: ub.apply.som(X, np.ones((4, 2)), (2, 2), epochs=3), TypeError, "epochs"),
    ],
)
def test_invalid_arguments(blobs, call, error, match):
    X, _ = blobs
    with pytest.raises(error, match=match):
        call(X)


def test_apply_lists_every_method_and_pickles():
    names = [
        "batch_som",
        "efcm",
        "fcm",
        "kmeans",
        "rcm",
        "rscm",
        "rmcm",
        "rmcm2",
        "som",
        "som_olp",
        "stvq",
    ]
    assert ub.apply.__all__ == ub.steps.apply.__all__ == names
    for name in names:
        function = getattr(ub.apply, name)
        assert function.__wrapped__ is getattr(ub.steps.apply, name)
        assert pickle.loads(pickle.dumps(function)) is function
