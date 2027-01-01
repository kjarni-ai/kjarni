//! Grouping vectors into clusters: average-linkage agglomerative clustering
//! on cosine distance, scikit-learn's
//! `AgglomerativeClustering(metric="cosine", linkage="average")`.
//!
//! Every vector starts as its own cluster, and the two closest clusters merge
//! until the closest pair is `Cut::Distance` apart or more, or until
//! `Cut::Count` clusters are left. The distance between two clusters is the
//! mean cosine distance (1 − cosine similarity) between their members, so 0
//! is the same direction, 1 unrelated and 2 opposite.
//!
//! The merges are found with the nearest-neighbour chain, in O(n²) time,
//! holding the n(n−1)/2 distances between vectors as f32: 10,000 vectors take
//! 200 MB.

use std::fmt;

use serde::Serialize;

/// Where merging stops.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Cut {
    /// Clusters this far apart or more stay apart, a cosine distance between
    /// 0 and 2. scikit-learn's `distance_threshold`.
    Distance(f32),
    /// Merge until this many clusters are left. scikit-learn's `n_clusters`.
    Count(usize),
}

/// One cluster: the vectors in it, by index, in order, and the one that
/// stands for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Cluster {
    pub members: Vec<usize>,
    /// The member whose direction is closest to the mean of the members'
    /// unit vectors; the lowest index on a tie, scores within 1e-9 counting as
    /// one, so either of two members is the first.
    pub representative: usize,
}

/// Why vectors could not be clustered.
#[derive(Debug, Clone, PartialEq)]
pub enum ClusterError {
    /// The vectors are not all the same length, or have none.
    Dimension {
        index: usize,
        len: usize,
        dim: usize,
    },
    /// A vector is all zeros or has a value that is not finite, so it has no
    /// direction.
    NoDirection { index: usize },
    /// The distance is not a finite number above 0, or the count is 0 or more
    /// than the vectors.
    Cut(Cut),
    /// The distance table would not fit in memory.
    TooMany { vectors: usize },
}

impl fmt::Display for ClusterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dimension { index, len, dim } => {
                write!(f, "vector {index} has {len} values, expected {dim}")
            }
            Self::NoDirection { index } => write!(
                f,
                "vector {index} is all zeros or not finite, so it has no direction to cluster by"
            ),
            Self::Cut(Cut::Distance(d)) => write!(
                f,
                "the distance to stop at must be a number above 0 (a cosine distance, up to 2); got {d}"
            ),
            Self::Cut(Cut::Count(c)) => write!(
                f,
                "the number of clusters must be between 1 and the number of vectors; got {c}"
            ),
            Self::TooMany { vectors } => write!(
                f,
                "{vectors} vectors need a {} MB distance table, more than can be allocated",
                (*vectors as u128 * vectors.saturating_sub(1) as u128 / 2 * 4) >> 20
            ),
        }
    }
}

impl std::error::Error for ClusterError {}

/// Clusters `vectors`, largest cluster first, ties by first member.
///
/// ```
/// use kjarni_search::cluster::{cluster, Cut};
/// let v = [[1.0, 0.1], [1.0, 0.0], [0.0, 1.0]];
/// let c = cluster(&v, Cut::Distance(0.3)).unwrap();
/// assert_eq!(c[0].members, [0, 1]);
/// assert_eq!(c[1].members, [2]);
/// ```
pub fn cluster<V: AsRef<[f32]>>(vectors: &[V], cut: Cut) -> Result<Vec<Cluster>, ClusterError> {
    if vectors.is_empty() {
        return cluster_flat(&[], 1, cut);
    }
    let dim = vectors[0].as_ref().len();
    let mut flat = Vec::with_capacity(vectors.len() * dim);
    for (index, v) in vectors.iter().enumerate() {
        let v = v.as_ref();
        if v.len() != dim || dim == 0 {
            return Err(ClusterError::Dimension {
                index,
                len: v.len(),
                dim,
            });
        }
        flat.extend_from_slice(v);
    }
    cluster_flat(&flat, dim, cut)
}

/// [`cluster`] for vectors laid end to end, `dim` values each, as the
/// bindings and the browser hold them.
pub fn cluster_flat(data: &[f32], dim: usize, cut: Cut) -> Result<Vec<Cluster>, ClusterError> {
    if dim == 0 || !data.len().is_multiple_of(dim) {
        return Err(ClusterError::Dimension {
            index: data.len() / dim.max(1),
            len: if dim == 0 { 0 } else { data.len() % dim },
            dim,
        });
    }
    let n = data.len() / dim;
    match cut {
        Cut::Distance(d) if !(d.is_finite() && d > 0.0) => return Err(ClusterError::Cut(cut)),
        Cut::Count(c) if n > 0 && (c == 0 || c > n) => return Err(ClusterError::Cut(cut)),
        _ => {}
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let unit = unit_vectors(data, dim)?;
    let mut merges = linkage(&unit, n, dim)?;
    // Average linkage never merges closer than an earlier merge, so the
    // clusters at a cut are the shortest merges, whatever order they were
    // found in. Stable, as scipy sorts them.
    merges.sort_by(|a, b| a.0.total_cmp(&b.0));
    let applied = match cut {
        Cut::Distance(t) => merges.iter().take_while(|m| m.0 < t).count(),
        Cut::Count(c) => n - c,
    };

    let mut parent: Vec<usize> = (0..n).collect();
    for &(_, a, b) in &merges[..applied] {
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        parent[ra.max(rb)] = ra.min(rb);
    }
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let r = root(&mut parent, i);
        groups[r].push(i);
    }
    let mut groups: Vec<Vec<usize>> = groups.into_iter().filter(|g| !g.is_empty()).collect();
    groups.sort_by(|a, b| b.len().cmp(&a.len()).then(a[0].cmp(&b[0])));

    Ok(groups
        .into_iter()
        .map(|members| {
            let representative = representative(&unit, dim, &members);
            Cluster {
                members,
                representative,
            }
        })
        .collect())
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn unit_vectors(data: &[f32], dim: usize) -> Result<Vec<f64>, ClusterError> {
    let mut unit: Vec<f64> = data.iter().map(|&x| x as f64).collect();
    for (index, v) in unit.chunks_exact_mut(dim).enumerate() {
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(ClusterError::NoDirection { index });
        }
        v.iter_mut().for_each(|x| *x /= norm);
    }
    Ok(unit)
}

/// The member closest in direction to the members' mean unit vector.
fn representative(unit: &[f64], dim: usize, members: &[usize]) -> usize {
    let mut mean = vec![0.0f64; dim];
    for &m in members {
        for (a, b) in mean.iter_mut().zip(&unit[m * dim..(m + 1) * dim]) {
            *a += b / members.len() as f64;
        }
    }
    let scores: Vec<f64> = members
        .iter()
        .map(|&m| {
            unit[m * dim..(m + 1) * dim]
                .iter()
                .zip(&mean)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect();
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let first = scores.iter().position(|&s| s >= top - 1e-9).unwrap_or(0);
    members[first]
}

/// The upper triangle of an n × n distance table, row by row.
struct Distances {
    d: Vec<f32>,
    row_start: Vec<usize>,
    /// `row_start[i].wrapping_sub(i + 1)` so `index(i, j)` for `i < j` is `row_base[i].wrapping_add(j)`.
    row_base: Vec<usize>,
}

impl Distances {
    fn from_unit_vectors(unit: &[f64], n: usize, dim: usize) -> Result<Self, ClusterError> {
        let len = n * (n - 1) / 2;
        let mut d: Vec<f32> = Vec::new();
        d.try_reserve_exact(len)
            .map_err(|_| ClusterError::TooMany { vectors: n })?;

        let mut row_start = Vec::with_capacity(n);
        let mut row_base = Vec::with_capacity(n);
        let mut offset = 0usize;
        for i in 0..n {
            row_start.push(offset);
            row_base.push(offset.wrapping_sub(i + 1));
            offset += n - 1 - i;
        }

        if n < 64 {
            for i in 0..n {
                let a = &unit[i * dim..(i + 1) * dim];
                for j in i + 1..n {
                    let b = &unit[j * dim..(j + 1) * dim];
                    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                    // scipy clips the cosine distance to [0, 2].
                    d.push((1.0 - dot).clamp(0.0, 2.0) as f32);
                }
            }
        } else {
            fill_upper_triangle_faer(unit, n, dim, &mut d);
        }

        Ok(Self {
            d,
            row_start,
            row_base,
        })
    }

    #[inline]
    fn at(&self, i: usize, j: usize) -> f32 {
        self.d[self.index(i, j)]
    }

    #[inline]
    fn index(&self, i: usize, j: usize) -> usize {
        let (i, j) = if i < j { (i, j) } else { (j, i) };
        self.row_base[i].wrapping_add(j)
    }
}

#[inline]
fn faer_par(n: usize) -> faer::Par {
    #[cfg(not(target_arch = "wasm32"))]
    if n >= 256 {
        return faer::Par::rayon(0);
    }
    let _ = n;
    faer::Par::Seq
}

/// Fills the upper triangle (`i < j`) of cosine distances `(1 - dot).clamp(0, 2)`
/// using blocked `f64` matrix multiplication in row strips to keep scratch memory
/// bounded at `O(BLOCK_ROWS * n)`.
fn fill_upper_triangle_faer(unit: &[f64], n: usize, dim: usize, d: &mut Vec<f32>) {
    const BLOCK_ROWS: usize = 256;
    let u = faer::MatRef::from_row_major_slice(unit, n, dim);
    let par = faer_par(n);
    let mut block_dots = vec![0.0f64; BLOCK_ROWS.min(n) * n];

    for i0 in (0..n).step_by(BLOCK_ROWS) {
        let rows = (i0 + BLOCK_ROWS).min(n) - i0;
        let cols = n - i0;
        let lhs = u.subrows(i0, rows);
        let rhs = u.subrows(i0, cols).transpose();
        let dst =
            faer::MatMut::from_row_major_slice_mut(&mut block_dots[..rows * cols], rows, cols);
        faer::linalg::matmul::matmul(dst, faer::Accum::Replace, lhs, rhs, 1.0f64, par);

        for r in 0..rows {
            let row_dots = &block_dots[r * cols + r + 1..(r + 1) * cols];
            d.extend(
                row_dots
                    .iter()
                    .map(|&dot| (1.0 - dot).clamp(0.0, 2.0) as f32),
            );
        }
    }
}

/// Every merge as (distance, a, b), where a and b are vectors in the two
/// clusters merged, in the order the chain finds them.
fn linkage(unit: &[f64], n: usize, dim: usize) -> Result<Vec<(f32, usize, usize)>, ClusterError> {
    let mut dist = Distances::from_unit_vectors(unit, n, dim)?;

    let mut size = vec![1usize; n];
    // Kept sorted ascending so scanning `before` then `after` breaks ties by lowest cluster ID.
    let mut active: Vec<usize> = (0..n).collect();
    let mut chain: Vec<usize> = Vec::with_capacity(n);
    let mut merges = Vec::with_capacity(n - 1);

    for _ in 1..n {
        if chain.is_empty() {
            chain.push(active[0]);
        }
        // Walk to nearer and nearer neighbours until two are each other's
        // nearest; the one before on the chain wins a tie, so the walk ends.
        let (x, y, xy_dist) = loop {
            let x = chain[chain.len() - 1];
            let prev = (chain.len() >= 2).then(|| chain[chain.len() - 2]);
            let prev_d = prev.map_or(f32::INFINITY, |p| dist.at(x, p));
            let mut best = prev;
            let mut best_d = prev_d;

            // `active` stays sorted ascending: scanning `before` then `after`
            // visits candidates in ascending cluster ID order so ties break by lowest ID.
            let split = active.partition_point(|&k| k < x);
            let before = &active[..split];
            let after = &active[split + 1..];

            let d = &dist.d;
            let row_base = &dist.row_base;
            for &k in before {
                let dk = d[row_base[k].wrapping_add(x)];
                if dk < best_d {
                    best_d = dk;
                    best = Some(k);
                }
            }
            let row_x = &d[dist.row_start[x]..];
            for &k in after {
                let dk = row_x[k - x - 1];
                if dk < best_d {
                    best_d = dk;
                    best = Some(k);
                }
            }

            let b = best.expect("two clusters are left");
            if Some(b) == prev {
                chain.truncate(chain.len() - 2);
                break (x, b, prev_d);
            }
            chain.push(b);
        };

        merges.push((xy_dist, x.min(y), x.max(y)));

        // Remove `x` before updating distances so `active` only holds `y` and surviving clusters.
        let pos_x = active.partition_point(|&k| k < x);
        debug_assert_eq!(active[pos_x], x);
        active.remove(pos_x);

        let pos_y = active.partition_point(|&k| k < y);
        debug_assert_eq!(active[pos_y], y);

        // x joins y: the mean distance to the merged cluster, weighted by size.
        let (sx, sy) = (size[x] as f64, size[y] as f64);
        let s = sx + sy;
        let d = &mut dist.d;
        let row_start = &dist.row_start;
        let row_base = &dist.row_base;
        let rx = row_start[x];
        let ry = row_start[y];

        if x < y {
            for &k in &active[..pos_x] {
                let bk = row_base[k];
                let merged =
                    (sx * d[bk.wrapping_add(x)] as f64 + sy * d[bk.wrapping_add(y)] as f64) / s;
                d[bk.wrapping_add(y)] = merged as f32;
            }
            for &k in &active[pos_x..pos_y] {
                let by = row_base[k].wrapping_add(y);
                let merged = (sx * d[rx + k - x - 1] as f64 + sy * d[by] as f64) / s;
                d[by] = merged as f32;
            }
            for &k in &active[pos_y + 1..] {
                let iy = ry + k - y - 1;
                let merged = (sx * d[rx + k - x - 1] as f64 + sy * d[iy] as f64) / s;
                d[iy] = merged as f32;
            }
        } else {
            for &k in &active[..pos_y] {
                let bk = row_base[k];
                let merged =
                    (sx * d[bk.wrapping_add(x)] as f64 + sy * d[bk.wrapping_add(y)] as f64) / s;
                d[bk.wrapping_add(y)] = merged as f32;
            }
            for &k in &active[pos_y + 1..pos_x] {
                let iy = ry + k - y - 1;
                let merged = (sx * d[row_base[k].wrapping_add(x)] as f64 + sy * d[iy] as f64) / s;
                d[iy] = merged as f32;
            }
            for &k in &active[pos_x..] {
                let iy = ry + k - y - 1;
                let merged = (sx * d[rx + k - x - 1] as f64 + sy * d[iy] as f64) / s;
                d[iy] = merged as f32;
            }
        }

        size[y] += size[x];
    }
    Ok(merges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn golden() -> Value {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/golden/cluster.json"
        );
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn vectors(g: &Value) -> Vec<Vec<f32>> {
        g["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| {
                v.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect()
            })
            .collect()
    }

    fn expected(clusters: &Value) -> Vec<Cluster> {
        clusters
            .as_array()
            .unwrap()
            .iter()
            .map(|c| Cluster {
                members: c["members"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| m.as_u64().unwrap() as usize)
                    .collect(),
                representative: c["representative"].as_u64().unwrap() as usize,
            })
            .collect()
    }

    /// scikit-learn 1.10's clusters and representatives, cut at six
    /// distances: from nearly every vector alone to one cluster.
    #[test]
    fn distance_cuts_match_scikit_learn() {
        let g = golden();
        let v = vectors(&g);
        for case in g["by_threshold"].as_array().unwrap() {
            let t = case["threshold"].as_f64().unwrap() as f32;
            let got = cluster(&v, Cut::Distance(t)).unwrap();
            assert_eq!(got, expected(&case["clusters"]), "distance {t}");
        }
    }

    /// scikit-learn's clusters at seven counts, from 1 to every vector alone.
    #[test]
    fn count_cuts_match_scikit_learn() {
        let g = golden();
        let v = vectors(&g);
        for case in g["by_count"].as_array().unwrap() {
            let k = case["count"].as_u64().unwrap() as usize;
            let got = cluster(&v, Cut::Count(k)).unwrap();
            assert_eq!(got, expected(&case["clusters"]), "count {k}");
        }
    }

    /// The flat layout gives what separate vectors give.
    #[test]
    fn flat_vectors_cluster_the_same() {
        let g = golden();
        let v = vectors(&g);
        let flat: Vec<f32> = v.concat();
        assert_eq!(
            cluster_flat(&flat, v[0].len(), Cut::Distance(0.3)).unwrap(),
            cluster(&v, Cut::Distance(0.3)).unwrap()
        );
    }

    /// Length does not matter, only direction.
    #[test]
    fn scaling_a_vector_changes_nothing() {
        let g = golden();
        let mut v = vectors(&g);
        let before = cluster(&v, Cut::Distance(0.3)).unwrap();
        v[3].iter_mut().for_each(|x| *x *= 40.0);
        v[17].iter_mut().for_each(|x| *x *= 0.01);
        assert_eq!(cluster(&v, Cut::Distance(0.3)).unwrap(), before);
    }

    #[test]
    fn no_vectors_give_no_clusters() {
        let none: [[f32; 2]; 0] = [];
        assert!(cluster(&none, Cut::Distance(0.3)).unwrap().is_empty());
        assert!(cluster(&none, Cut::Count(1)).unwrap().is_empty());
    }

    #[test]
    fn one_vector_is_one_cluster() {
        let c = cluster(&[[0.5f32, 2.0]], Cut::Count(1)).unwrap();
        assert_eq!(
            c,
            [Cluster {
                members: vec![0],
                representative: 0
            }]
        );
    }

    /// Identical vectors are at distance 0, below any cut.
    #[test]
    fn identical_vectors_always_merge() {
        let v = [[1.0f32, 2.0, 3.0]; 4];
        let c = cluster(&v, Cut::Distance(1e-6)).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].representative, 0);
    }

    #[test]
    fn bad_input_is_refused_with_a_reason() {
        let ragged: Vec<Vec<f32>> = vec![vec![1.0, 0.0], vec![1.0]];
        let err = cluster(&ragged, Cut::Count(1)).unwrap_err();
        assert_eq!(
            err,
            ClusterError::Dimension {
                index: 1,
                len: 1,
                dim: 2
            }
        );
        let zero = [[1.0f32, 0.0], [0.0, 0.0]];
        assert_eq!(
            cluster(&zero, Cut::Count(1)).unwrap_err(),
            ClusterError::NoDirection { index: 1 }
        );
        let nan = [[1.0f32, f32::NAN]];
        assert_eq!(
            cluster(&nan, Cut::Count(1)).unwrap_err(),
            ClusterError::NoDirection { index: 0 }
        );
        let two = [[1.0f32, 0.0], [0.0, 1.0]];
        for cut in [
            Cut::Count(0),
            Cut::Count(3),
            Cut::Distance(0.0),
            Cut::Distance(f32::NAN),
        ] {
            let err = cluster(&two, cut).unwrap_err();
            assert!(
                matches!((err.clone(), cut), (ClusterError::Cut(Cut::Count(a)), Cut::Count(b)) if a == b)
                    || matches!((err.clone(), cut), (ClusterError::Cut(Cut::Distance(a)), Cut::Distance(b)) if a.to_bits() == b.to_bits()),
                "{cut:?}: {err:?}"
            );
        }
        let err = cluster_flat(&[1.0, 2.0, 3.0], 2, Cut::Count(1)).unwrap_err();
        assert!(err.to_string().contains("expected 2"), "{err}");
    }

    fn synthetic_embeddings(n: usize, dim: usize, centers: usize) -> Vec<f32> {
        let mut state: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_f32 = || -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };
        let mut proto = vec![0.0f32; centers * dim];
        for x in &mut proto {
            *x = next_f32();
        }
        let mut data = Vec::with_capacity(n * dim);
        for i in 0..n {
            let c = i % centers;
            let base = &proto[c * dim..(c + 1) * dim];
            for &b in base {
                data.push(b + 0.3 * next_f32());
            }
        }
        data
    }

    fn scalar_linkage_reference(unit: &[f64], n: usize, dim: usize) -> Vec<(f32, usize, usize)> {
        let idx = |i: usize, j: usize| -> usize {
            let (i, j) = if i < j { (i, j) } else { (j, i) };
            n * i - i * (i + 1) / 2 + j - i - 1
        };
        let mut d = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            let a = &unit[i * dim..(i + 1) * dim];
            for j in i + 1..n {
                let b = &unit[j * dim..(j + 1) * dim];
                let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                d.push((1.0 - dot).clamp(0.0, 2.0) as f32);
            }
        }
        let mut size = vec![1usize; n];
        let mut active = vec![true; n];
        let mut chain = Vec::with_capacity(n);
        let mut merges = Vec::with_capacity(n - 1);
        let mut first = 0;
        for _ in 1..n {
            if chain.is_empty() {
                while !active[first] {
                    first += 1;
                }
                chain.push(first);
            }
            let (x, y) = loop {
                let x = chain[chain.len() - 1];
                let prev = (chain.len() >= 2).then(|| chain[chain.len() - 2]);
                let mut best = prev;
                let mut best_d = prev.map_or(f32::INFINITY, |p| d[idx(x, p)]);
                for (k, &alive) in active.iter().enumerate() {
                    if alive && k != x {
                        let dk = d[idx(x, k)];
                        if dk < best_d {
                            best_d = dk;
                            best = Some(k);
                        }
                    }
                }
                let b = best.unwrap();
                if Some(b) == prev {
                    chain.truncate(chain.len() - 2);
                    break (x, b);
                }
                chain.push(b);
            };
            merges.push((d[idx(x, y)], x.min(y), x.max(y)));
            let (sx, sy) = (size[x] as f64, size[y] as f64);
            for (k, &alive) in active.iter().enumerate() {
                if alive && k != x && k != y {
                    let merged = (sx * d[idx(k, x)] as f64 + sy * d[idx(k, y)] as f64) / (sx + sy);
                    let at = idx(k, y);
                    d[at] = merged as f32;
                }
            }
            size[y] += size[x];
            active[x] = false;
        }
        merges
    }

    #[test]
    fn two_vectors_edge_cases() {
        let same = [[1.0f32, 0.0], [2.0, 0.0]];
        let c = cluster(&same, Cut::Distance(1e-6)).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].members, [0, 1]);

        let ortho = [[1.0f32, 0.0], [0.0, 1.0]];
        let c = cluster(&ortho, Cut::Distance(0.5)).unwrap();
        assert_eq!(c.len(), 2);
        let c = cluster(&ortho, Cut::Count(1)).unwrap();
        assert_eq!(c.len(), 1);

        let opp = [[1.0f32, 0.0], [-1.0, 0.0]];
        let c = cluster(&opp, Cut::Distance(1.99)).unwrap();
        assert_eq!(c.len(), 2);
    }

    #[test]
    fn distances_table_invariants() {
        for n in [2, 64, 260] {
            let dim = 32;
            let data = synthetic_embeddings(n, dim, 6);
            let unit = unit_vectors(&data, dim).unwrap();
            let dist = Distances::from_unit_vectors(&unit, n, dim).unwrap();
            assert_eq!(dist.d.len(), n * (n - 1) / 2);

            for i in 0..n {
                for j in i + 1..n {
                    let a = &unit[i * dim..(i + 1) * dim];
                    let b = &unit[j * dim..(j + 1) * dim];
                    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                    let expected = (1.0 - dot).clamp(0.0, 2.0) as f32;
                    let dij = dist.at(i, j);
                    let dji = dist.at(j, i);
                    assert_eq!(dij, dji, "symmetry at ({i}, {j})");
                    assert!((0.0..=2.0).contains(&dij), "clamped distance {dij}");
                    assert!(
                        (dij - expected).abs() <= 1e-6,
                        "mismatch at n={n}, ({i}, {j}): {dij} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn multi_cluster_synthetic_embeddings_match_scalar_reference() {
        for (n, dim, centers) in [(64, 32, 5), (257, 384, 12), (300, 64, 10)] {
            let data = synthetic_embeddings(n, dim, centers);
            let unit = unit_vectors(&data, dim).unwrap();
            let got = linkage(&unit, n, dim).unwrap();
            let want = scalar_linkage_reference(&unit, n, dim);
            assert_eq!(got.len(), want.len());
            for (step, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.1, w.1, "n={n}, step={step} left");
                assert_eq!(g.2, w.2, "n={n}, step={step} right");
                assert!(
                    (g.0 - w.0).abs() <= 1e-6,
                    "n={n}, step={step} dist: {} vs {}",
                    g.0,
                    w.0
                );
            }
        }
    }

    #[test]
    fn duplicate_tie_breaking_above_gemm_threshold_matches_reference() {
        let mut data = Vec::with_capacity(100 * 16);
        for i in 0..100 {
            let mut v = vec![0.0f32; 16];
            v[i % 4] = if i % 8 < 4 { 1.0 } else { -1.0 };
            data.extend_from_slice(&v);
        }
        let unit = unit_vectors(&data, 16).unwrap();
        let got = linkage(&unit, 100, 16).unwrap();
        let want = scalar_linkage_reference(&unit, 100, 16);
        assert_eq!(got, want);

        let c = cluster_flat(&data, 16, Cut::Distance(0.1)).unwrap();
        assert_eq!(c.len(), 8);
        assert!(c.iter().all(|g| g.representative == g.members[0]));
    }
}
