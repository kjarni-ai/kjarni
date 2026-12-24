"""Reference for the clustering tests in crates/kjarni-search/src/cluster.rs:
scikit-learn's AgglomerativeClustering with cosine distance and average
linkage, cut at distance thresholds and at cluster counts, on seeded vectors
in five themes of different sizes plus a few strays.

Each cut lists its clusters largest first, ties by first member, members in
order, and each cluster's representative: the member whose direction is
closest to the mean of the members' unit vectors, the lowest index on a tie
(scores within 1e-9).

usage: python cluster.py WORK_DIR   (writes tests/golden/cluster.json)
"""
import sys

import numpy as np
import sklearn
from sklearn.cluster import AgglomerativeClustering

from _common import write

rng = np.random.default_rng(355)
DIM = 12
SIZES = [12, 9, 7, 5, 3]
centres = rng.normal(size=(len(SIZES), DIM))
points = [c + 0.35 * rng.normal(size=(n, DIM)) for c, n in zip(centres, SIZES)]
points.append(rng.normal(size=(4, DIM)))
x = np.concatenate(points).astype(np.float32)
x = x[rng.permutation(len(x))]
n = len(x)

unit = x.astype(np.float64)
unit /= np.linalg.norm(unit, axis=1, keepdims=True)


def clusters(labels):
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(int(label), []).append(i)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    out = []
    for g in ordered:
        mean = unit[g].mean(axis=0)
        score = unit[g] @ mean
        # Scores within 1e-9 are a tie, as between the two members of a pair.
        first = int(np.flatnonzero(score >= score.max() - 1e-9)[0])
        out.append({"members": g, "representative": g[first]})
    return out


def model(**kw):
    return AgglomerativeClustering(metric="cosine", linkage="average", compute_distances=True, **kw).fit(x)


# The merge distances, so no cut sits on a near-tie the f32 distance table
# could decide the other way.
merges = np.sort(model(n_clusters=1).distances_)

by_threshold = []
for t in [0.02, 0.1, 0.3, 0.6, 0.9, 1.5]:
    assert np.min(np.abs(merges - t)) > 1e-4, t
    by_threshold.append({"threshold": t, "clusters": clusters(model(n_clusters=None, distance_threshold=t).labels_)})

by_count = []
for k in [1, 2, 3, 5, 8, 20, n]:
    if 1 < k < n:
        gap = merges[n - k] - merges[n - k - 1]
        assert gap > 1e-5, k
    by_count.append({"count": k, "clusters": clusters(model(n_clusters=k).labels_)})

write("cluster", {
    "sklearn": sklearn.__version__,
    "vectors": [[float(v) for v in row] for row in x],
    "by_threshold": by_threshold,
    "by_count": by_count,
})
print(f"{n} vectors, {len(merges)} merges", file=sys.stderr)
