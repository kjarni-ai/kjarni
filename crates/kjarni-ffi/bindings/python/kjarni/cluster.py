"""Grouping vectors into clusters, with no model.

    from kjarni import Embedder, cluster

    texts = ["Arrived late", "Shipping took weeks", "Too small", "Runs small"]
    groups = cluster(Embedder("minilm-l6-v2").encode_batch(texts), distance=0.5)
    for g in groups:
        print(len(g.members), texts[g.representative])

Average-linkage clustering on cosine distance, scikit-learn's
``AgglomerativeClustering(metric="cosine", linkage="average")``: clusters
``distance`` apart or more stay apart, or merging stops at ``count`` clusters.
"""

from ctypes import POINTER, byref, c_float, c_size_t
from dataclasses import dataclass
from typing import List, Optional, Sequence

from ._ffi import _lib, check_error

_lib.kjarni_cluster.restype = int
_lib.kjarni_cluster.argtypes = [
    POINTER(c_float), c_size_t, c_size_t, c_float, c_size_t,
    POINTER(c_size_t), POINTER(c_size_t), POINTER(c_size_t),
]


@dataclass
class Cluster:
    """One cluster: its vectors by index, in order, and the one that stands
    for it, the member closest in direction to the cluster's mean."""

    members: List[int]
    representative: int


def cluster(
    vectors: "Sequence[Sequence[float]]",
    *,
    distance: Optional[float] = None,
    count: Optional[int] = None,
) -> List[Cluster]:
    """Group ``vectors``, largest cluster first, ties by first member.

    Give exactly one of ``distance`` (a cosine distance above 0, up to 2: 0 is
    the same direction, 1 unrelated) or ``count`` (how many clusters to end
    with). ``vectors`` is a list of lists or a (n, dim) numpy array.
    """
    if (distance is None) == (count is None):
        raise ValueError("give one of distance or count")
    if count is not None and count < 1:
        raise ValueError(f"count must be at least 1; got {count}")

    if hasattr(vectors, "shape"):
        import numpy

        arr = numpy.ascontiguousarray(vectors, dtype=numpy.float32)
        if arr.ndim != 2:
            raise ValueError(f"expected a 2-D array of vectors; got {arr.ndim}-D")
        n, dim = arr.shape
        data = arr.ctypes.data_as(POINTER(c_float))
        keep = arr
    else:
        rows = [list(v) for v in vectors]
        n = len(rows)
        dim = len(rows[0]) if rows else 0
        for i, row in enumerate(rows):
            if len(row) != dim:
                raise ValueError(f"vector {i} has {len(row)} values, expected {dim}")
        keep = (c_float * (n * dim))(*[x for row in rows for x in row])
        data = keep

    labels = (c_size_t * max(n, 1))()
    reps = (c_size_t * max(n, 1))()
    k = c_size_t(0)
    err = _lib.kjarni_cluster(
        data, n, dim, distance if distance is not None else 0.0, count or 0, labels, reps, byref(k)
    )
    del keep
    check_error(err)

    groups: List[List[int]] = [[] for _ in range(k.value)]
    for i in range(n):
        groups[labels[i]].append(i)
    return [Cluster(members=g, representative=reps[c]) for c, g in enumerate(groups)]
