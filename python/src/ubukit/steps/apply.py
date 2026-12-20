"""The functions of ``ubukit.apply`` as generators: trained prototypes, fixed,
applied to new data.

SOM-OLP's iterations are observable here and can take new rows by ``send``
(the same points, moved); the other methods assign once.
"""

from .._cluster import apply_efcm as efcm
from .._cluster import apply_fcm as fcm
from .._cluster import apply_kmeans as kmeans
from .._cluster import apply_rcm as rcm
from .._cluster import apply_rmcm as rmcm
from .._cluster import apply_rmcm2 as rmcm2
from .._cluster import apply_rscm as rscm
from .._som import apply_batch_som as batch_som
from .._som import apply_som as som
from .._som import apply_som_olp as som_olp
from .._som import apply_stvq as stvq

__all__ = [  # noqa: RUF022  # Rough methods follow publication order.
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
