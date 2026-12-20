"""UbuKit: fuzzy, rough and classical clustering, self-organizing maps,
evaluation metrics and TPE search on NumPy and SciPy.

Every fitting function runs to the end and returns a Result. ``steps`` holds
the same functions as generators that yield a Progress after every iteration,
whose ``result()`` is the Result as if the run had stopped there:

    for p in ub.steps.som_olp(X, (10, 10), lam=0.5, gamma=1.0):
        draw(p.result())

``apply`` holds the functions that apply trained prototypes to new data,
the prototypes fixed.
"""

from . import apply, steps
from ._core import Progress, Result
from ._core import stepwise as _stepwise
from ._metrics import (
    Neighborhood,
    ami,
    ari,
    centroid_spearman,
    continuity,
    demap,
    distance_spearman,
    knn_recall,
    lcmc,
    neighborhood_scores,
    trustworthiness,
)
from ._tpe import TPE, TPEResult, choice, integer, loguniform, minimize, uniform

# The fitting functions: each runs its generator in ``steps`` to the end.
kmeans = _stepwise(steps.kmeans)
fcm = _stepwise(steps.fcm)
efcm = _stepwise(steps.efcm)
rcm = _stepwise(steps.rcm)
rscm = _stepwise(steps.rscm)
rmcm = _stepwise(steps.rmcm)
rmcm2 = _stepwise(steps.rmcm2)
som = _stepwise(steps.som)
batch_som = _stepwise(steps.batch_som)
som_olp = _stepwise(steps.som_olp)
stvq = _stepwise(steps.stvq)

__version__ = "0.4.0"

__all__ = [  # noqa: RUF022  # Rough methods follow publication order.
    "TPE",
    "Neighborhood",
    "Progress",
    "Result",
    "TPEResult",
    "ami",
    "apply",
    "ari",
    "batch_som",
    "centroid_spearman",
    "choice",
    "continuity",
    "demap",
    "distance_spearman",
    "efcm",
    "fcm",
    "integer",
    "kmeans",
    "knn_recall",
    "lcmc",
    "loguniform",
    "minimize",
    "neighborhood_scores",
    "rcm",
    "rscm",
    "rmcm",
    "rmcm2",
    "som",
    "som_olp",
    "steps",
    "stvq",
    "trustworthiness",
    "uniform",
]
