"""Generate fixtures.json: Python's public names and reference results, which the
JavaScript port must match.

Every case fixes its initialization explicitly (or uses deterministic PCA), so
both languages walk the same iterates. Run from the repository root:

    python fixtures/generate.py
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np

import ubukit as ub

PATH = Path(__file__).with_name("fixtures.json")


def _datasets() -> dict:
    rng = np.random.default_rng(1)
    blobs = np.vstack([rng.normal(c, 0.6, (20, 2)) for c in ([0, 0], [4, 0], [1, 4])])
    grid_init = np.column_stack(
        [np.tile(np.linspace(-1, 5, 4), 3), np.repeat(np.linspace(-1, 5, 3), 4)]
    )
    labels = np.random.default_rng(2)
    correlated = np.random.default_rng(6).normal(size=(60, 2)) @ [[1.0, 0.0], [0.6, 0.8]]
    return {
        "blobs": blobs,
        "centers": np.array([[0.5, 0.5], [3.0, 1.0], [1.0, 3.0]]),
        "grid_init": grid_init,
        "high": np.random.default_rng(3).normal(size=(40, 5)),
        "low": np.random.default_rng(4).normal(size=(40, 2)),
        "wide": np.random.default_rng(5).normal(size=(30, 100)) * np.linspace(3, 0.1, 100),
        "standard": (correlated - correlated.mean(axis=0)) / correlated.std(axis=0),
        # Unit coordinates given as an array: Q = 3 > D, negative, not normalized.
        "coordinates": np.random.default_rng(7).normal(size=(7, 3)) * 2.5 - 1.0,
        # New points for trained prototypes, and a single point (fewer points than centers).
        "probe": np.random.default_rng(8).normal(1.5, 2.0, (9, 2)),
        "one": np.array([[2.0, 1.0]]),
        "labels_a": labels.integers(0, 4, 50),
        "labels_b": labels.integers(0, 3, 50),
        # Clusters large enough that the expected-MI sums are windowed.
        "labels_c": labels.integers(0, 2, 400),
        "labels_d": labels.integers(0, 3, 400),
    }


# (method, data, positional args, options); strings in args/options name datasets.
CASES = [
    ("kmeans", "blobs", [3], {"init": "centers"}),
    ("fcm", "blobs", [3], {"init": "centers", "m": 2.0, "tol": 1e-10}),
    ("fcm", "blobs", [3], {"init": "centers", "m": 1.5, "tol": 1e-10}),
    ("efcm", "blobs", [3], {"init": "centers", "tau": 2.0, "tol": 1e-10}),
    ("rcm", "blobs", [3], {"init": "centers", "alpha": 1.3}),
    ("rcm", "blobs", [3], {"init": "centers", "alpha": 1.2, "beta": 0.4, "p": 2.0}),
    ("rscm", "probe", [3], {"init": "centers", "delta": 3.0}),
    ("rmcm", "blobs", [3], {"init": "centers", "delta": 0.8}),
    ("rmcm2", "probe", [3], {"init": "centers", "delta": 3.0}),
    ("batch_som", "blobs", [[3, 4]], {"init": "grid_init", "epochs": 8}),
    ("batch_som", "blobs", [[3, 4]], {"epochs": 8}),
    ("som", "blobs", [[3, 4]], {"init": "grid_init", "epochs": 2, "shuffle": False}),
    ("stvq", "blobs", [[3, 4]], {"sigma": 0.7, "lam": 1.5, "init": "grid_init", "max_iter": 5}),
    (
        "stvq",
        "blobs",
        ["coordinates"],
        {"sigma": 1.4, "lam": 1.5, "continuous": True, "max_iter": 5},
    ),
    ("som_olp", "blobs", [[3, 4]], {"lam": 0.5, "gamma": 1.0, "tol": 1e-10}),
    # PCA initialization with D > 64 > N, and with axes whose components tie.
    ("som_olp", "wide", [[3, 4]], {"lam": 50.0, "gamma": 1.0, "max_iter": 5}),
    ("som_olp", "standard", [[3, 4]], {"lam": 0.5, "gamma": 1.0, "max_iter": 5}),
    ("som", "blobs", ["coordinates"], {"epochs": 2, "shuffle": False}),
    ("som_olp", "blobs", ["coordinates"], {"lam": 0.5, "gamma": 1.0, "max_iter": 5}),
    # Prototypes applied to new data, fixed.
    ("apply.kmeans", "probe", ["centers"], {}),
    ("apply.fcm", "probe", ["centers"], {"m": 1.5}),
    ("apply.fcm", "one", ["centers"], {"m": 2.0}),
    ("apply.efcm", "probe", ["centers"], {"tau": 2.0}),
    ("apply.rcm", "probe", ["centers"], {"alpha": 1.3, "beta": 0.2, "p": 1.0}),
    # A p whose reciprocal overflows: (1 + 0)^(1/p) is 1, which JavaScript's ** is not.
    ("apply.rcm", "probe", ["centers"], {"alpha": 1.3, "beta": 0.0, "p": 1e-320}),
    ("apply.rscm", "blobs", ["centers"], {"delta": 2.5}),
    ("apply.rmcm", "probe", ["centers"], {"delta": 1.5}),
    ("apply.rmcm2", "blobs", ["centers"], {"delta": 2.5}),
    ("apply.som", "probe", ["grid_init", [3, 4]], {}),
    ("apply.batch_som", "probe", ["grid_init", [3, 4]], {}),
    ("apply.stvq", "probe", ["grid_init", [3, 4]], {"sigma": 0.7, "lam": 1.5, "continuous": True}),
    ("apply.som_olp", "probe", ["grid_init", [3, 4]], {"lam": 0.5, "gamma": 1.0}),
    ("apply.som_olp", "probe", ["grid_init", [3, 4]], {"lam": 2.0, "gamma": 1.0, "max_iter": 3}),
]
METRICS = [
    ("ari", ["labels_a", "labels_b"], {}),
    *[
        ("ami", ["labels_a", "labels_b"], {"average": a})
        for a in ("arithmetic", "geometric", "min", "max")
    ],
    ("ami", ["labels_c", "labels_d"], {}),
    ("trustworthiness", ["high", "low", 5], {}),
    ("continuity", ["high", "low", 5], {}),
    # Several k at once: one value per k, in their order.
    ("trustworthiness", ["high", "low", [8, 3, 5]], {}),
    ("continuity", ["high", "low", [8, 3, 5]], {}),
    ("knn_recall", ["high", "low", [8, 3, 5, 8]], {}),
    ("lcmc", ["high", "low", 8], {}),
    ("neighborhood_scores", ["high", "low", [8, 3, 8]], {}),
    ("distance_spearman", ["high", "low"], {}),
    ("centroid_spearman", ["high", "low", list(range(5)) * 8], {}),
    ("demap", ["high", "low", 5], {}),
    # Disconnected components and an explicit zero edge between coincident points.
    ("demap", [[[0], [0], [1], [10], [13]], [[1], [2], [4], [6], [8]], 1], {}),
]


def _function(name):
    """A public function by its dotted name under ubukit, such as "apply.fcm"."""
    function = ub
    for part in name.split("."):
        function = getattr(function, part)
    return function


def _resolve(value, data):
    return data[value] if isinstance(value, str) and value in data else value


def build() -> dict:
    data = _datasets()
    cases = []
    for method, X, args, options in CASES:
        r = _function(method)(
            data[X],
            *[tuple(a) if isinstance(a, list) else _resolve(a, data) for a in args],
            **{k: _resolve(v, data) for k, v in options.items()},
        )
        expect = {"centers": r.centers, "labels": r.labels}
        if r.membership is not None:
            expect["membership"] = r.membership
        if r.embedding is not None:
            expect["embedding"] = r.embedding
        if r.unit_coordinates is not None:
            expect["unit_coordinates"] = r.unit_coordinates
        expect |= {"n_iter": r.n_iter, "history": r.history, "stop_reason": r.stop_reason}
        cases.append({"method": method, "X": X, "args": args, "options": options, "expect": expect})
    for method, args, options in METRICS:
        value = getattr(ub, method)(*[_resolve(a, data) for a in args], **options)
        cases.append({"method": method, "args": args, "options": options, "expect": value})
    api = {
        "ubukit": ub.__all__,
        "steps": ub.steps.__all__,
        "apply": ub.apply.__all__,
        "steps.apply": ub.steps.apply.__all__,
    }
    return json.loads(json.dumps({"api": api, "data": data, "cases": cases}, default=_jsonable))


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def dumps(fixtures: dict) -> str:
    """JSON with the names, then one dataset or case per line, so a diff names what changed."""
    compact = partial(json.dumps, separators=(",", ":"))
    api = compact(fixtures["api"])
    data = ",\n".join(f"{json.dumps(k)}:{compact(v)}" for k, v in fixtures["data"].items())
    cases = ",\n".join(compact(case) for case in fixtures["cases"])
    return f'{{"api":{api},\n"data":{{\n{data}\n}},\n"cases":[\n{cases}\n]}}\n'


if __name__ == "__main__":
    PATH.write_text(dumps(build()), encoding="utf-8", newline="\n")
    print(f"wrote {PATH}")
