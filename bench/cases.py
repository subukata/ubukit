"""Benchmark cases and their data. To benchmark a new algorithm, add a case.

A case calls a UbuKit function (snake_case; JavaScript uses camelCase) with
arguments and options in which strings naming a field of the case's dataset
are replaced by that field. Datasets are generated from a fixed seed at the
base size times the size factor (--size), so every run sees the same data;
real data (scikit-learn's digits) are used whole at every size.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Case:
    name: str
    method: str
    data: str
    args: tuple
    options: dict = field(default_factory=dict)
    # Measures computed from the result: "ari" (against the dataset's y),
    # "qe" (mean squared distance to the nearest prototype) or a named score.
    quality: tuple = ("qe",)
    # Deterministic work: Python and JavaScript must give the same quality.
    parity: bool = True
    # With --quality, run the default initialization over several seeds
    # (drop "init", vary "seed") instead of the fixed work.
    seeded: bool = False


CLUSTERING = ("ari", "qe")
LOCAL_SCORES = ("trustworthiness", "continuity", "knn_recall", "lcmc")
GIVEN = {"init": "init"}  # the dataset's fixed initial centers
HIGH_D_FCM = {"m": 1.2, "max_iter": 30, "tol": 0.0}
NUMBA = {"engine": "numba"}
STVQ10 = {"sigma": 0.7, "lam": 5.0, "max_iter": 10, "tol": 0.0}
OLP30 = {"lam": 5.0, "gamma": 1.0, "max_iter": 30, "tol": 0.0}
OLP10 = OLP30 | {"max_iter": 10}

CASES = [
    Case("kmeans", "kmeans", "blobs", ("X", 10), GIVEN, CLUSTERING, seeded=True),
    Case("kmeans overlap", "kmeans", "overlap", ("X", 10), GIVEN, CLUSTERING, seeded=True),
    Case("kmeans noise", "kmeans", "noise", ("X", 10), GIVEN, ("qe",), seeded=True),
    Case("kmeans K=100", "kmeans", "blobs100", ("X", 100), GIVEN, CLUSTERING, seeded=True),
    Case("kmeans D=64", "kmeans", "latent64", ("X", 10), GIVEN, CLUSTERING, seeded=True),
    Case("kmeans D=784", "kmeans", "latent784", ("X", 10), GIVEN, CLUSTERING, seeded=True),
    Case("kmeans digits", "kmeans", "digits", ("X", 10), GIVEN, CLUSTERING, seeded=True),
    Case("fcm", "fcm", "blobs", ("X", 10), GIVEN, CLUSTERING, seeded=True),
    Case("fcm overlap", "fcm", "overlap", ("X", 10), GIVEN, CLUSTERING, seeded=True),
    # m = 2 collapses the prototypes from about five dimensions on (m* = 1.48
    # for latent784); 1.2 is below m* for both, as advised for high dimensions.
    # A fixed number of iterations: from the given start, m = 1.2 converges
    # over hundreds, which takes long and lets rounding move the languages apart.
    Case("fcm D=64", "fcm", "latent64", ("X", 10), GIVEN | HIGH_D_FCM, CLUSTERING, seeded=True),
    Case("fcm D=784", "fcm", "latent784", ("X", 10), GIVEN | HIGH_D_FCM, CLUSTERING, seeded=True),
    # m* = 1.36 for the standardized digits.
    Case("fcm digits", "fcm", "digits", ("X", 10), GIVEN | HIGH_D_FCM, CLUSTERING, seeded=True),
    Case("efcm", "efcm", "blobs", ("X", 10), GIVEN | {"tau": 5.0}, CLUSTERING, seeded=True),
    Case("rcm", "rcm", "blobs", ("X", 10), GIVEN | {"alpha": 1.2}, CLUSTERING, seeded=True),
    Case("rscm", "rscm", "small", ("X", 10), GIVEN | {"delta": 4.0}, CLUSTERING, seeded=True),
    Case("rmcm", "rmcm", "small", ("X", 10), GIVEN | {"delta": 3.0}, CLUSTERING, seeded=True),
    Case("rmcm2", "rmcm2", "small", ("X", 10), GIVEN | {"delta": 4.0}, CLUSTERING, seeded=True),
    Case("batch_som", "batch_som", "blobs", ("X", (10, 10)), {"epochs": 20}),
    Case("batch_som D=784", "batch_som", "latent784", ("X", (10, 10)), {"epochs": 5}),
    Case("batch_som 30x30", "batch_som", "small", ("X", (30, 30)), {"epochs": 10}),
    Case(
        "som", "som", "small", ("X", (10, 10)), {"epochs": 2, "seed": 0}, parity=False, seeded=True
    ),
    # A large map: memory or time that grows with the square of the units shows here.
    Case("som 40x40", "som", "small", ("X", (40, 40)), {"epochs": 1, "seed": 0}, parity=False),
    Case("som D=784", "som", "latent784", ("X", (10, 10)), {"epochs": 1, "seed": 0}, parity=False),
    Case("stvq", "stvq", "small", ("X", (10, 10)), STVQ10),
    Case("stvq 20x20", "stvq", "small", ("X", (20, 20)), STVQ10),
    Case(
        "som_olp",
        "som_olp",
        "small",
        ("X", (10, 10)),
        OLP30,
    ),
    Case(
        "som_olp D=64",
        "som_olp",
        "latent64",
        ("X", (10, 10)),
        OLP10,
    ),
    Case(
        "som_olp 20x20",
        "som_olp",
        "small",
        ("X", (20, 20)),
        OLP10,
    ),
    Case("som_olp digits", "som_olp", "digits", ("X", (10, 10)), OLP30),
    Case("trustworthiness", "trustworthiness", "embed", ("X", "Y", 10), quality=("value",)),
    Case("knn_recall", "knn_recall", "embed", ("X", "Y", 10), quality=("value",)),
    Case("lcmc", "lcmc", "embed", ("X", "Y", 10), quality=("value",)),
    Case(
        "neighborhood_scores", "neighborhood_scores", "embed", ("X", "Y", 10), quality=LOCAL_SCORES
    ),
    Case(
        "neighborhood_scores k=1",
        "neighborhood_scores",
        "geometry",
        ("X", "Y", 1),
        quality=LOCAL_SCORES,
    ),
    Case(
        "neighborhood_scores k=50",
        "neighborhood_scores",
        "geometry",
        ("X", "Y", 50),
        quality=LOCAL_SCORES,
    ),
    Case(
        "distance_spearman",
        "distance_spearman",
        "geometry",
        ("X", "Y"),
        quality=("value",),
    ),
    Case(
        "centroid_spearman",
        "centroid_spearman",
        "embed",
        ("X", "Y", "classes"),
        quality=("value",),
    ),
    Case("demap", "demap", "geometry", ("X", "Y", 10), quality=("value",)),
    # Score the same three layouts, separately or sharing the reference and each layout.
    Case(
        "embedding separate",
        "embedding_search",
        "geometry",
        ("X", "Y", 3, False),
        quality=("value",),
    ),
    Case(
        "embedding shared",
        "embedding_search",
        "geometry",
        ("X", "Y", 3, True),
        quality=("value",),
    ),
    # A search's pattern: one Neighborhood of X scores 5 embeddings, both metrics at 3 k.
    Case("neighborhood reuse", "neighborhood_reuse", "embed", ("X", "Y", 5), quality=("value",)),
    # Trained prototypes applied to new data: the dataset's centers, fixed.
    Case("kmeans apply", "apply.kmeans", "blobs", ("X", "init"), quality=("ari",)),
    Case("kmeans apply D=784", "apply.kmeans", "latent784", ("X", "init"), quality=("ari",)),
    Case("batch_som apply 64x64", "apply.batch_som", "large_map", ("X", "units", (64, 64))),
    Case("fcm apply", "apply.fcm", "blobs", ("X", "init"), {"m": 2.0}, ("ari",)),
    Case(
        "stvq apply",
        "apply.stvq",
        "small",
        ("X", "init", (2, 5)),
        {"sigma": 0.7, "lam": 5.0},
        ("ari",),
    ),
    Case(
        "som_olp apply",
        "apply.som_olp",
        "small",
        ("X", "init", (2, 5)),
        {"lam": 5.0, "gamma": 1.0},
        ("ari",),
    ),
    Case(
        "som_olp apply D=784",
        "apply.som_olp",
        "latent784",
        ("X", "init", (2, 5)),
        OLP10,
        ("ari",),
    ),
    Case("ari", "ari", "labels", ("a", "b"), quality=("value",)),
    Case("ami", "ami", "labels", ("a", "b"), quality=("value",)),
    Case("tpe", "tpe_sphere", "none", (200,), {"seed": 0}, ("value",), parity=False),
    Case("tpe choice", "tpe_choice", "none", (1000, 10000), {"seed": 0}, ("value",), parity=False),
    # Python's compiled kernels (engine="numba"); only Python runs these.
    Case("kmeans numba", "kmeans", "blobs", ("X", 10), GIVEN | NUMBA, CLUSTERING, seeded=True),
    Case("kmeans numba K=100", "kmeans", "blobs100", ("X", 100), GIVEN | NUMBA, CLUSTERING),
    Case("kmeans numba D=784", "kmeans", "latent784", ("X", 10), GIVEN | NUMBA, CLUSTERING),
    Case("fcm numba", "fcm", "blobs", ("X", 10), GIVEN | NUMBA, CLUSTERING, seeded=True),
    Case("fcm numba D=784", "fcm", "latent784", ("X", 10), GIVEN | HIGH_D_FCM | NUMBA, CLUSTERING),
    Case("efcm numba", "efcm", "blobs", ("X", 10), GIVEN | {"tau": 5.0} | NUMBA, CLUSTERING),
    Case("rcm numba", "rcm", "blobs", ("X", 10), GIVEN | {"alpha": 1.2} | NUMBA, CLUSTERING),
    Case("som_olp numba", "som_olp", "small", ("X", (10, 10)), OLP30 | NUMBA),
    Case("som_olp numba 20x20", "som_olp", "small", ("X", (20, 20)), OLP10 | NUMBA),
    Case("kmeans numba digits", "kmeans", "digits", ("X", 10), GIVEN | NUMBA, CLUSTERING),
    Case("fcm numba digits", "fcm", "digits", ("X", 10), GIVEN | HIGH_D_FCM | NUMBA, CLUSTERING),
    Case("som_olp numba digits", "som_olp", "digits", ("X", (10, 10)), OLP30 | NUMBA),
    Case(
        "som numba",
        "som",
        "small",
        ("X", (10, 10)),
        {"epochs": 2, "seed": 0, "engine": "numba"},
        parity=False,
        seeded=True,
    ),
    # The kernel's gain over NumPy shrinks as each sample's work grows with D.
    Case(
        "som numba D=784",
        "som",
        "latent784",
        ("X", (10, 10)),
        {"epochs": 1, "seed": 0, "engine": "numba"},
        parity=False,
    ),
    Case(
        "trustworthiness numba",
        "trustworthiness",
        "embed",
        ("X", "Y", 10),
        {"engine": "numba"},
        ("value",),
    ),
    Case("ami numba", "ami", "labels", ("a", "b"), {"engine": "numba"}, ("value",)),
]


def _blobs(n, rng, k=10, spread=5.0):
    centers = rng.uniform(-spread, spread, (k, 16))
    y = rng.permutation(np.arange(n) % k)
    X = centers[y] + rng.normal(size=(n, 16))
    return {"X": X, "y": y, "init": X[rng.choice(n, k, replace=False)] + 0.01}


def _latent(n, rng, d, k=10, q=8, noise=0.3):
    """Clusters in a q-dimensional subspace, with noise in all d dimensions,
    as images whose pixels vary together (64: 8x8 digits; 784: 28x28)."""
    basis = np.linalg.qr(rng.normal(size=(d, q)))[0]
    centers = rng.uniform(-5.0, 5.0, (k, q))
    y = rng.permutation(np.arange(n) % k)
    X = (centers[y] + rng.normal(size=(n, q))) @ basis.T + noise * rng.normal(size=(n, d))
    return {"X": X, "y": y, "init": X[rng.choice(n, k, replace=False)] + 0.01}


def _digits(n, rng):
    """scikit-learn's 8x8 digits (1,797 images, shipped with the package), standardized."""
    from sklearn.datasets import load_digits  # scikit-learn is the benchmark's reference

    X, y = load_digits(return_X_y=True)
    sd = X.std(axis=0)
    X = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)  # constant border pixels stay 0
    return {"X": X, "y": y, "init": X[rng.choice(len(X), 10, replace=False)] + 0.01}


def _noise(n, rng):
    X = rng.uniform(-1, 1, (n, 16))
    return {"X": X, "init": X[rng.choice(n, 10, replace=False)] + 0.01}


def _embed(n, rng):
    X = rng.normal(size=(n, 16))
    return {"X": X, "Y": X[:, :2] + 0.3 * rng.normal(size=(n, 2)), "classes": np.arange(n) % 20}


def _labels(n, rng):
    return {"a": rng.integers(0, 50, n), "b": rng.integers(0, 40, n)}


# name: (size at factor 1, generator)
DATA = {
    "large_map": (
        512,
        lambda n, rng: {"X": rng.normal(size=(n, 256)), "units": rng.normal(size=(4096, 256))},
    ),
    "blobs": (20_000, _blobs),
    "overlap": (20_000, lambda n, rng: _blobs(n, rng, spread=1.0)),
    "noise": (20_000, _noise),
    "blobs100": (20_000, lambda n, rng: _blobs(n, rng, k=100)),
    "small": (5_000, _blobs),
    "latent64": (5_000, lambda n, rng: _latent(n, rng, 64)),
    "latent784": (2_000, lambda n, rng: _latent(n, rng, 784)),
    "digits": (1_797, _digits),
    "embed": (3_000, _embed),
    "geometry": (800, _embed),  # all-pairs shortest paths and distance ranks
    "labels": (1_000_000, _labels),
    "none": (0, lambda n, rng: {}),
}
SIZES = {"smoke": 0.03, "s": 0.25, "m": 1.0, "l": 4.0}
REAL = {"digits"}  # real data, used whole at every size


def dataset(name: str, factor: float) -> tuple[int, dict]:
    """Return (n, fields) of a dataset; the seed depends only on its name."""
    base, generate = DATA[name]
    n = base if name in REAL else max(int(base * factor), 120) if base else 0
    return n, generate(n, np.random.default_rng(zlib.crc32(name.encode())))
