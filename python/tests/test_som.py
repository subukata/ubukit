import tracemalloc

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.special import softmax, xlogy

import ubukit as ub
from ubukit._som import _grid, _pca_init


def test_batch_som_matches_dense_kernel_reference(blobs):
    X, _ = blobs
    rows, cols, epochs, s0, s1 = 4, 5, 6, 3.0, 0.5
    W = np.random.default_rng(0).normal(2, 2, (rows * cols, 2))
    R = _grid((rows, cols))
    ref = W.copy()
    for t in range(epochs):
        s = s0 * (s1 / s0) ** (t / (epochs - 1))
        bmu = cdist(X, ref, "sqeuclidean").argmin(axis=1)
        H = np.exp(-cdist(R[bmu], R, "sqeuclidean") / (2 * s * s))
        ref = H.T @ X / H.sum(axis=0)[:, None]
    r = ub.batch_som(X, (rows, cols), epochs=epochs, sigma=s0, sigma_end=s1, init=W)
    np.testing.assert_allclose(r.centers, ref, atol=1e-10)
    np.testing.assert_array_equal(r.embedding, R[r.labels])


def test_online_som_matches_reference_loop(blobs):
    X, _ = blobs
    W = np.random.default_rng(1).normal(2, 2, (9, 2))
    R = _grid((3, 3))
    ref, steps, t = W.copy(), 2 * len(X), 0
    for _ in range(2):
        for x in X:
            f = t / (steps - 1)
            s, eta = 1.0 * (0.5 / 1.0) ** f, 0.5 * (0.01 / 0.5) ** f
            b = ((ref - x) ** 2).sum(axis=1).argmin()
            h = np.exp(-((R - R[b]) ** 2).sum(axis=1) / (2 * s * s))
            ref += eta * h[:, None] * (x - ref)
            t += 1
    r = ub.som(X, (3, 3), epochs=2, sigma=1.0, init=W, shuffle=False)
    np.testing.assert_allclose(r.centers, ref, atol=1e-10)


def test_som_seed_and_shuffle(blobs):
    X, _ = blobs
    a = ub.som(X, (3, 3), epochs=1, seed=3)
    b = ub.som(X, (3, 3), epochs=1, seed=3)
    np.testing.assert_array_equal(a.centers, b.centers)


@pytest.mark.parametrize("grid", [(2, 3), [[0.0], [0.3], [1.0], [2.0], [2.0], [3.5]]])
def test_stvq_matches_the_neighborhood_objective_at_every_step(blobs, grid):
    # Directly convolve every distance and membership. Row normalization
    # makes H asymmetric even on a rectangular grid with edges.
    X, _ = blobs
    R = _grid(grid)
    W = np.random.default_rng(2).normal(2, 2, (len(R), 2))
    sigma, lam = 0.7, 1.5
    H = np.exp(-cdist(R, R, "sqeuclidean") / (2 * sigma**2))
    H /= H.sum(axis=1, keepdims=True)
    history = []
    for p in ub.steps.stvq(X, grid, sigma=sigma, lam=lam, init=W, max_iter=8, tol=0):
        cost = cdist(X, W, "sqeuclidean") @ H.T
        P = softmax(-cost / lam, axis=1)
        history.append(np.sum(P * cost) + lam * np.sum(xlogy(P, P)))
        weights = P @ H
        W = weights.T @ X / weights.sum(axis=0)[:, None]
        r = p.result()
        np.testing.assert_allclose(r.membership, P, atol=1e-11, rtol=1e-10)
        np.testing.assert_allclose(r.centers, W, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(r.history, history, rtol=1e-11)
        np.testing.assert_array_equal(r.labels, P.argmax(axis=1))
    assert len(history) == 8
    assert np.all(np.diff(history) <= 1e-10)


def test_stvq_continuous_only_changes_the_embedding():
    X, W, R = [[-2], [0], [2]], [[-1], [1]], np.array([[-2, 1], [2, 3]])
    options = {"sigma": 2.0, "lam": 1.0}
    fit = ub.stvq(X, R, **options, init=W, max_iter=1)
    fixed = ub.apply.stvq(X, W, R, **options)
    np.testing.assert_array_equal(fixed.centers, W)
    np.testing.assert_array_equal(fixed.membership, fit.membership)
    np.testing.assert_array_equal(fixed.history, fit.history)
    assert (fixed.n_iter, fixed.stop_reason) == (1, "schedule")
    for discrete, continuous in [
        (fit, ub.stvq(X, R, **options, init=W, max_iter=1, continuous=True)),
        (fixed, ub.apply.stvq(X, W, R, **options, continuous=True)),
        (fixed, next(ub.steps.apply.stvq(X, W, R, **options, continuous=True)).result()),
    ]:
        np.testing.assert_array_equal(discrete.labels, [0, 0, 1])
        np.testing.assert_array_equal(discrete.embedding, R[discrete.labels])
        np.testing.assert_allclose(continuous.embedding, discrete.membership @ R)
        np.testing.assert_array_equal(continuous.embedding[1], [0, 2])
        for field in (
            "membership",
            "centers",
            "labels",
            "history",
            "unit_coordinates",
            "n_iter",
            "stop_reason",
        ):
            np.testing.assert_array_equal(getattr(continuous, field), getattr(discrete, field))


@pytest.mark.parametrize("grid", [(1, 2), [[0], [1]]])
def test_stvq_tiny_width_and_temperature(grid):
    X, W = [[0], [1], [2]], [[0], [2]]
    r = ub.apply.stvq(X, W, grid, sigma=1e-320, lam=1e-320)
    np.testing.assert_array_equal(r.membership, [[1, 0], [0.5, 0.5], [0, 1]])
    np.testing.assert_array_equal(r.history, [1])


@pytest.mark.parametrize(
    "name, value", [("sigma", 0), ("lam", -1), ("sigma", np.inf), ("continuous", 1)]
)
def test_stvq_checks_options(name, value):
    options = {"sigma": 1.0, "lam": 1.0, name: value}
    with pytest.raises(ValueError, match=name):
        ub.stvq([[0], [1]], (1, 2), **options)
    with pytest.raises(ValueError, match=name):
        ub.apply.stvq([[0]], [[0], [1]], (1, 2), **options)


def test_stvq_coincident_prototypes_stay_tied_at_low_temperature():
    r = ub.apply.stvq([[0, 0]], np.ones((6, 2)), (2, 3), sigma=0.7, lam=1e-20)
    np.testing.assert_array_equal(r.membership, np.full((1, 6), 1 / 6))
    np.testing.assert_array_equal(r.labels, [0])


def test_stvq_divides_coordinate_differences_before_squaring():
    # The first two units are one sigma apart even when sigma squared underflows.
    def probabilities(s):
        return ub.apply.stvq([[0]], [[0], [1], [2]], [[0], [s], [2]], sigma=s, lam=0.5).membership

    np.testing.assert_array_equal(probabilities(1e-180), probabilities(1e-3))


def test_stvq_grid_avoids_a_dense_neighborhood_matrix():
    X = np.random.default_rng(0).normal(size=(20, 3))
    tracemalloc.start()
    try:
        ub.stvq(X, (64, 64), sigma=0.7, lam=1, max_iter=1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 12 * 2**20  # a 4096 x 4096 matrix alone would take 128 MiB


def test_som_olp_matches_original_update_order(blobs):
    X, _ = blobs
    lam, gamma, n_iter = 0.7, 0.5, 12
    R = _grid((3, 4))
    W0 = np.random.default_rng(2).normal(2, 2, (12, 2))
    # Original order: P0 from W0, then V/W from old P, then new P.
    P = softmax(-cdist(X, W0, "sqeuclidean") / lam, axis=1)
    for _ in range(n_iter - 1):
        V, W = P @ R, P.T @ X / P.sum(axis=0)[:, None]
        P = softmax(
            -(cdist(X, W, "sqeuclidean") + gamma * cdist(V, R, "sqeuclidean")) / lam, axis=1
        )
    r = ub.som_olp(X, (3, 4), lam=lam, gamma=gamma, init=W0, max_iter=n_iter, tol=0)
    np.testing.assert_allclose(r.membership, P, atol=1e-9)
    np.testing.assert_allclose(r.embedding, P @ R, atol=1e-9)
    np.testing.assert_allclose(r.centers, P.T @ X / P.sum(axis=0)[:, None], atol=1e-9)


def test_som_olp_history_is_the_objective(blobs):
    # Two iterations from given prototypes, against the definition (the
    # history uses an identity that holds at the memberships of the costs).
    X, _ = blobs
    lam, gamma = 0.7, 0.5
    R = _grid((3, 4))
    W0 = np.random.default_rng(2).normal(2, 2, (12, 2))
    cost = cdist(X, W0, "sqeuclidean")
    P = softmax(-cost / lam, axis=1)
    expected = [np.sum(P * cost) + lam * np.sum(xlogy(P, P))]
    W = P.T @ X / P.sum(axis=0)[:, None]
    cost = cdist(X, W, "sqeuclidean") + gamma * cdist(P @ R, R, "sqeuclidean")
    P = softmax(-cost / lam, axis=1)
    expected.append(np.sum(P * cost) + lam * np.sum(xlogy(P, P)))
    r = ub.som_olp(X, (3, 4), lam=lam, gamma=gamma, init=W0, max_iter=2, tol=0)
    np.testing.assert_allclose(r.history, expected, rtol=1e-12)


def test_som_olp_accepts_arbitrary_unit_coordinates(blobs):
    X, _ = blobs
    R = np.random.default_rng(0).uniform(size=(7, 3))
    r = ub.som_olp(X, R, lam=1.0, gamma=1.0)
    assert r.embedding.shape == (300, 3)
    np.testing.assert_allclose(r.membership.sum(axis=1), 1.0)
    np.testing.assert_array_equal(ub.som_olp(X, R.tolist(), lam=1.0, gamma=1.0).centers, r.centers)


@pytest.mark.parametrize("shape", [(3, 4), (1, 5), (5, 1), (1, 1)])
def test_unit_coordinates_of_rectangular_grids(blobs, shape):
    # (row, col) in grid steps, unit j = row * cols + col: not normalized.
    X, _ = blobs
    rows, cols = shape
    expected = np.array([(j // cols, j % cols) for j in range(rows * cols)], dtype=float)
    runs = [
        ub.som(X, shape, epochs=1, seed=0),
        ub.batch_som(X, shape, epochs=2),
        ub.som_olp(X, shape, lam=1.0, gamma=1.0, max_iter=3),
    ]
    for r in runs:
        np.testing.assert_array_equal(r.unit_coordinates, expected)
        assert len(r.centers) == rows * cols


def test_unit_coordinates_give_the_embedding(blobs):
    # Given coordinates come back as given; the embedding is read from them.
    X, _ = blobs
    coordinates = np.random.default_rng(4).normal(size=(7, 3)) * 2.5 - 1.0
    online = ub.som(X, coordinates, epochs=1, seed=0)
    olp = ub.som_olp(X, coordinates, lam=1.0, gamma=1.0, max_iter=5)
    batch = ub.batch_som(X, (3, 4), epochs=3)
    for r in (online, olp):
        np.testing.assert_array_equal(r.unit_coordinates, coordinates)
    for r in (online, batch):
        np.testing.assert_array_equal(r.embedding, r.unit_coordinates[r.labels])
    np.testing.assert_allclose(olp.embedding, olp.membership @ olp.unit_coordinates, atol=1e-12)
    line = ub.som_olp(X, [[-2.0], [0.5], [3.0]], lam=1.0, gamma=1.0, max_iter=3)
    np.testing.assert_array_equal(line.unit_coordinates, [[-2.0], [0.5], [3.0]])
    for r in (ub.kmeans(X, 3, seed=0), ub.fcm(X, 3, seed=0)):
        assert r.unit_coordinates is None


def test_pca_init_spans_principal_axes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3)) * [5.0, 2.0, 0.1]
    X -= X.mean(axis=0)
    W = _pca_init(X, _grid((3, 3)), 2.0)
    assert np.abs(W[:, 2]).max() < 0.1
    assert np.ptp(W[:, 0]) > np.ptp(W[:, 1]) > 0
    np.testing.assert_allclose(W.mean(axis=0), 0, atol=1e-12)


def test_pca_init_orientation_does_not_depend_on_rounding():
    # Standardized 2-D data have axes (1, +-1)/sqrt(2) whose components tie in
    # magnitude; reordering the rows changes only the rounding.
    R = _grid((3, 4))
    for seed in range(30):
        rng = np.random.default_rng(seed)
        Z = rng.normal(size=(200, 2)) @ [[1.0, 0.0], [0.6, 0.8]]
        X = (Z - Z.mean(axis=0)) / Z.std(axis=0)
        W = _pca_init(X - X.mean(axis=0), R, 2.0)
        P = X[rng.permutation(200)]
        np.testing.assert_allclose(_pca_init(P - P.mean(axis=0), R, 2.0), W, atol=1e-9)


def test_pca_init_agrees_between_gram_matrices():
    # 20 x 50 data use X X^T; three stacked copies (60 x 50) have the same
    # covariance and use X^T X.
    X = np.random.default_rng(1).normal(size=(20, 50)) * np.linspace(3, 0.1, 50)
    X -= X.mean(axis=0)
    R = _grid((3, 4))
    np.testing.assert_allclose(
        _pca_init(X, R, 2.0), _pca_init(np.vstack([X, X, X]), R, 2.0), atol=1e-10
    )


def test_tiny_values_take_the_ordinary_path():
    X = np.random.default_rng(0).normal(size=(300, 3))
    X[0, 0] = 1e-200
    r = ub.batch_som(X, (4, 4), epochs=3)
    assert np.isfinite(r.centers).all()


def test_tiny_widths_and_temperatures_reach_their_limits(blobs):
    # A width whose square underflows moves the winner alone, and a subnormal
    # temperature gives hard memberships; neither gives NaN or stands still.
    X, _ = blobs
    W0 = np.random.default_rng(3).normal(2, 2, (9, 2))
    tiny = {"sigma": 1e-200, "sigma_end": 1e-200}
    with np.errstate(all="raise"):
        batch = ub.batch_som(X, (3, 3), epochs=1, init=W0, **tiny)
        online = ub.som(X, (3, 3), epochs=1, init=W0, shuffle=False, **tiny)
        olp = ub.som_olp(X, (3, 3), lam=1e-320, gamma=1.0, init=W0, max_iter=3)
    labels = cdist(X, W0, "sqeuclidean").argmin(axis=1)
    cells = W0.copy()
    for j in np.unique(labels):
        cells[j] = X[labels == j].mean(axis=0)
    np.testing.assert_allclose(batch.centers, cells, atol=1e-12)
    ref, steps = W0.copy(), len(X)
    for t, x in enumerate(X):
        eta = 0.5 * (0.01 / 0.5) ** (t / (steps - 1))
        b = ((ref - x) ** 2).sum(axis=1).argmin()
        ref[b] += eta * (x - ref[b])
    np.testing.assert_allclose(online.centers, ref, atol=1e-12)
    assert set(np.unique(olp.membership)) == {0.0, 1.0}


def test_gamma_keeps_the_latent_costs_finite():
    # gamma times the squared extent of the units above 1e300 overflowed the
    # latent costs: the memberships were NaN, and the run reported "tol".
    X, R = [[0.0], [1.0]], [[0.0], [4.0]]
    with pytest.raises(ValueError, match="gamma is too large"):
        ub.som_olp(X, R, lam=1.0, gamma=1e308)
    with pytest.raises(ValueError, match="gamma is too large"):
        ub.apply.som_olp([[0.5]], [[0.0], [1.0]], R, lam=1.0, gamma=1e308)
    # Up to the bound (extent 16 here) the costs stay finite.
    r = ub.som_olp(X, R, init=[[0.0], [0.0]], lam=1.0, gamma=6e298, max_iter=3)
    assert np.isfinite(r.membership).all() and np.isfinite(r.history).all()
    # Units far from the origin: the latent costs come from coordinates
    # centered after subtracting the first unit, so coincident units cost
    # nothing wherever they are, and give what they give at the origin.
    # (Centered by their mean alone, units at 1e50 left a residual of 1e34
    # that JavaScript turned into costs of 1e37.)
    X, start = [[0.0], [0.7], [2.0]], [[j / 3] for j in range(6)]
    options = {"lam": 0.7, "gamma": 1.0, "init": start, "max_iter": 3, "tol": 0.0}
    far = ub.som_olp(X, [[1e50]] * 6, **options)
    near = ub.som_olp(X, [[0.0]] * 6, **options)
    np.testing.assert_array_equal(far.history, near.history)
    np.testing.assert_array_equal(far.membership, near.membership)
    # Their extent is 0, so no gamma is too large for them.
    assert np.isfinite(ub.som_olp(X, [[1e50]] * 6, **{**options, "gamma": 1e308}).history).all()


def test_the_start_and_the_objective_stay_in_float64():
    # A PCA start spread beyond the scale contract, and a temperature whose
    # objective (about -N T log K) overflows, gave NaN or -inf and "tol".
    # The start passes the scale check a given start passes, the lower bound
    # included: pca_scale = 1e-160 gave memberships of 1/2 and "tol".
    for scale, word in ((1e200, "large"), (1e-160, "small")):
        with pytest.raises(ValueError, match=f"pca_scale gives is too {word} in scale"):
            ub.som_olp([[-1.0], [1.0]], (2, 1), lam=1.0, gamma=0.0, pca_scale=scale)
    points = [[0.0], [1.0], [2.0]]
    with pytest.raises(ValueError, match=r"lam = 1e\+308 is too large"):
        ub.som_olp(points, points, lam=1e308, gamma=1.0, init=points)
    with pytest.raises(ValueError, match=r"tau = 1e\+308 is too large"):
        ub.efcm(points, 3, tau=1e308, init=points)


def test_the_start_does_not_depend_on_the_scale_of_the_data():
    # Scaled data, with the temperature scaled alike, give the same memberships:
    # JavaScript's principal axes were lost at 1e80 and 1e-100.
    P = np.array([[-3.0, -1.0], [-1.0, 2.0], [1.0, -2.0], [3.0, 1.0]])
    base = ub.som_olp(P, (3, 3), lam=1.0, gamma=0.0, max_iter=1).membership
    for scale in (1e80, 1e-100):
        scaled = ub.som_olp(P * scale, (3, 3), lam=scale**2, gamma=0.0, max_iter=1)
        np.testing.assert_allclose(scaled.membership, base, atol=1e-12)


def test_far_apart_schedule_ends_stay_finite(blobs):
    # sigma from 1e200 to 1e-200 (and lr from 1e-320 to 1): the ratio of the
    # ends over- or underflows, but the schedule never forms it. (Updates of
    # size lr = 1e-320 underflow, correctly.)
    X, _ = blobs
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        runs = [
            ub.som(X, (3, 3), epochs=2, sigma=1e200, sigma_end=1e-200, seed=0),
            ub.som(X, (3, 3), epochs=2, lr=1e-320, lr_end=1.0, seed=0),
            ub.batch_som(X, (3, 3), epochs=3, sigma=1e200, sigma_end=1e-200),
        ]
    for r in runs:
        assert np.isfinite(r.centers).all() and r.stop_reason == "schedule"


def test_online_som_memory_grows_with_the_units_not_their_square():
    # 4096 units: a table of all grid distances would take 128 MB.
    X = np.random.default_rng(0).normal(size=(20, 3))
    tracemalloc.start()
    try:
        ub.som(X, (64, 64), epochs=1, seed=0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 * 2**20


@pytest.mark.parametrize(
    "call",
    [
        lambda X: ub.batch_som(X, (0, 3)),
        lambda X: ub.batch_som(X, np.zeros((4, 2))),
        lambda X: ub.som(X, (3, 3), lr=1.5),
        lambda X: ub.som(X, (3, 3), sigma=0),
        lambda X: ub.som_olp(X, (3, 3), lam=0, gamma=1),
        lambda X: ub.som_olp(X, (3, 3), lam=1, gamma=-1),
        lambda X: ub.som_olp(X, (3, 3), lam=1, gamma=1, pca_scale=0.0),
        lambda X: ub.batch_som(X, (3, 3), init=np.zeros((4, 2))),
        lambda X: ub.som(X, (3, 3), init="random"),
    ],
)
def test_invalid_arguments(blobs, call):
    X, _ = blobs
    with pytest.raises(ValueError):
        call(X)
