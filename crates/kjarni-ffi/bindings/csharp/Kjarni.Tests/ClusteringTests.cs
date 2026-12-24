using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using Xunit;

namespace Kjarni.Tests
{
    public class ClusteringTests
    {
        // scikit-learn 1.10's clusters in tests/golden/cluster.json, from
        // scripts/references/cluster.py; the Rust tests hold to the same file.
        private static readonly JsonElement Golden = JsonDocument.Parse(
            File.ReadAllText(Path.Combine(Fixtures.RepoRoot, "tests", "golden", "cluster.json"))).RootElement;

        private static float[][] Vectors() =>
            Golden.GetProperty("vectors").EnumerateArray()
                .Select(v => v.EnumerateArray().Select(x => (float)x.GetDouble()).ToArray())
                .ToArray();

        private static void AssertClusters(JsonElement want, System.Collections.Generic.IReadOnlyList<Cluster> got, string what)
        {
            var expected = want.EnumerateArray().ToArray();
            Assert.True(expected.Length == got.Count, $"{what}: {got.Count} clusters, expected {expected.Length}");
            for (int c = 0; c < expected.Length; c++)
            {
                var members = expected[c].GetProperty("members").EnumerateArray().Select(m => m.GetInt32());
                Assert.True(members.SequenceEqual(got[c].Members), $"{what}: cluster {c}");
                Assert.Equal(expected[c].GetProperty("representative").GetInt32(), got[c].Representative);
            }
        }

        [Fact]
        public void DistanceCutsMatchScikitLearn()
        {
            var v = Vectors();
            foreach (var c in Golden.GetProperty("by_threshold").EnumerateArray())
            {
                var t = (float)c.GetProperty("threshold").GetDouble();
                AssertClusters(c.GetProperty("clusters"), Clustering.ByDistance(v, t), $"distance {t}");
            }
        }

        [Fact]
        public void CountCutsMatchScikitLearn()
        {
            var v = Vectors();
            foreach (var c in Golden.GetProperty("by_count").EnumerateArray())
            {
                var k = c.GetProperty("count").GetInt32();
                AssertClusters(c.GetProperty("clusters"), Clustering.ByCount(v, k), $"count {k}");
            }
        }

        [Fact]
        public void BadInputIsRefused()
        {
            Assert.Empty(Clustering.ByDistance(Array.Empty<float[]>(), 0.3f));
            var e = Assert.Throws<KjarniException>(() =>
                Clustering.ByDistance(new[] { new[] { 1f, 0f }, new[] { 0f, 0f } }, 0.3f));
            Assert.Contains("no direction", e.Message);
            e = Assert.Throws<KjarniException>(() => Clustering.ByCount(new[] { new[] { 1f, 0f } }, 2));
            Assert.Contains("number of clusters", e.Message);
            Assert.Throws<ArgumentException>(() =>
                Clustering.ByDistance(new[] { new[] { 1f, 0f }, new[] { 1f } }, 0.3f));
            Assert.Throws<ArgumentOutOfRangeException>(() => Clustering.ByDistance(new[] { new[] { 1f } }, 0f));
        }
    }
}
