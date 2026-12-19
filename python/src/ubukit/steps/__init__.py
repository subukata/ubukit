"""The fitting functions as generators.

Each yields a Progress after every iteration (every epoch for the online and
batch SOM), whose ``result()`` is the Result as if the run had stopped
there; takes new rows through ``send`` between iterations; and returns the
final Result. ``ubukit.fcm`` and the other fitting functions run these to
the end. ``steps.apply`` holds the generators of ``ubukit.apply``.

    run = steps.som_olp(X, (10, 10), lam=0.5, gamma=1.0)
    for p in run:
        draw(p.result())
"""

from .._cluster import efcm, fcm, kmeans, rcm, rmcm, rscm
from .._som import batch_som, som, som_olp, stvq
from . import apply

__all__ = [
    "apply",
    "batch_som",
    "efcm",
    "fcm",
    "kmeans",
    "rcm",
    "rmcm",
    "rscm",
    "som",
    "som_olp",
    "stvq",
]
