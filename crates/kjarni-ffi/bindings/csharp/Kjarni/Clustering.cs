using System;
using System.Collections.Generic;

namespace Kjarni
{
    /// <summary>
    /// One group of vectors: their indexes, in order, and the one that stands for the
    /// group, the member closest in direction to the group's mean.
    /// </summary>
    public sealed record Cluster(IReadOnlyList<int> Members, int Representative);

    /// <summary>
    /// Grouping vectors, such as embeddings, with no model: average-linkage clustering on
    /// cosine distance, scikit-learn's
    /// <c>AgglomerativeClustering(metric="cosine", linkage="average")</c>. A cosine
    /// distance is 0 for the same direction, 1 for unrelated and 2 for opposite. Clusters
    /// come largest first, ties by first member.
    /// </summary>
    public static class Clustering
    {
        /// <summary>Clusters <paramref name="distance"/> apart or more stay apart.</summary>
        public static IReadOnlyList<Cluster> ByDistance(IReadOnlyList<float[]> vectors, float distance)
        {
            if (!(distance > 0))
                throw new ArgumentOutOfRangeException(nameof(distance), distance, "the distance to stop at must be above 0");
            return Run(vectors, distance, 0);
        }

        /// <summary>Merging stops when <paramref name="count"/> clusters are left.</summary>
        public static IReadOnlyList<Cluster> ByCount(IReadOnlyList<float[]> vectors, int count)
        {
            if (count < 1)
                throw new ArgumentOutOfRangeException(nameof(count), count, "the number of clusters must be at least 1");
            return Run(vectors, 0, count);
        }

        private static IReadOnlyList<Cluster> Run(IReadOnlyList<float[]> vectors, float distance, int count)
        {
            if (vectors == null) throw new ArgumentNullException(nameof(vectors));
            int n = vectors.Count;
            if (n == 0) return Array.Empty<Cluster>();
            int dim = vectors[0]?.Length ?? 0;
            var flat = new float[Math.Max(n * dim, 1)];
            for (int i = 0; i < n; i++)
            {
                var v = vectors[i] ?? throw new ArgumentNullException(nameof(vectors), $"vector {i} is null");
                if (v.Length != dim)
                    throw new ArgumentException($"vector {i} has {v.Length} values, expected {dim}", nameof(vectors));
                Array.Copy(v, 0, flat, i * dim, dim);
            }
            var labels = new nuint[n];
            var reps = new nuint[n];
            var err = Native.kjarni_cluster(flat, (nuint)n, (nuint)dim, distance, (nuint)count, labels, reps, out var k);
            Native.CheckError(err);

            var members = new List<int>[(int)k];
            for (int c = 0; c < members.Length; c++) members[c] = new List<int>();
            for (int i = 0; i < n; i++) members[(int)labels[i]].Add(i);
            var clusters = new Cluster[members.Length];
            for (int c = 0; c < clusters.Length; c++)
                clusters[c] = new Cluster(members[c], (int)reps[c]);
            return clusters;
        }
    }
}
