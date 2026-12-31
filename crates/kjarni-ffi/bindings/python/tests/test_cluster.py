import json
import unittest

from _support import ROOT
from kjarni import Cluster, KjarniException, cluster

# scikit-learn 1.10's AgglomerativeClustering on seeded vectors, from
# scripts/references/cluster.py; the Rust tests hold to the same file.
GOLDEN = json.loads((ROOT / "tests" / "golden" / "cluster.json").read_text())


def expected(clusters):
    return [Cluster(members=c["members"], representative=c["representative"]) for c in clusters]


class ClusterTest(unittest.TestCase):
    def test_distance_cuts_match_scikit_learn(self):
        for case in GOLDEN["by_threshold"]:
            got = cluster(GOLDEN["vectors"], distance=case["threshold"])
            self.assertEqual(got, expected(case["clusters"]), case["threshold"])

    def test_count_cuts_match_scikit_learn(self):
        for case in GOLDEN["by_count"]:
            got = cluster(GOLDEN["vectors"], count=case["count"])
            self.assertEqual(got, expected(case["clusters"]), case["count"])

    def test_a_numpy_array_clusters_the_same(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("numpy is not installed")
        arr = numpy.array(GOLDEN["vectors"], dtype=numpy.float64)
        self.assertEqual(cluster(arr, distance=0.3), cluster(GOLDEN["vectors"], distance=0.3))

    def test_no_vectors_are_no_clusters(self):
        self.assertEqual(cluster([], distance=0.3), [])

    def test_bad_input_is_refused(self):
        with self.assertRaises(ValueError):
            cluster([[1.0, 0.0]])
        with self.assertRaises(ValueError):
            cluster([[1.0, 0.0]], distance=0.3, count=1)
        with self.assertRaises(ValueError):
            cluster([[1.0, 0.0], [1.0]], distance=0.3)
        with self.assertRaises(KjarniException) as e:
            cluster([[1.0, 0.0], [0.0, 0.0]], distance=0.3)
        self.assertIn("no direction", str(e.exception))
        with self.assertRaises(KjarniException) as e:
            cluster([[1.0, 0.0]], count=2)
        self.assertIn("number of clusters", str(e.exception))


if __name__ == "__main__":
    unittest.main()
