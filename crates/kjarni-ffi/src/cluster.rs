//! Clustering vectors, with no model: `kjarni::cluster` over the C ABI.

use crate::error::{KjarniErrorCode, set_last_error};
use kjarni::cluster::{Cut, cluster_flat};

/// Group `n` vectors of `dim` floats, laid end to end in `vectors`, by
/// average-linkage clustering on cosine distance (scikit-learn's
/// `AgglomerativeClustering(metric="cosine", linkage="average")`).
///
/// With `count` 0, clusters `distance` apart or more stay apart (a cosine
/// distance above 0, up to 2); otherwise merging stops at `count` clusters
/// and `distance` is ignored.
///
/// Clusters are numbered largest first, ties by first member. `labels_out[i]`
/// is vector i's cluster, `representatives_out[c]` the vector that stands for
/// cluster c (the member closest in direction to the cluster's mean), and
/// `num_clusters_out` how many there are. `n` 0 gives 0 clusters.
///
/// # Safety
///
/// - `vectors` must be null, or point to `n * dim` readable floats.
/// - `labels_out` and `representatives_out` must be null, or point to `n`
///   writable `size_t` each.
/// - `num_clusters_out` must be null or writable. It is set to 0 on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_cluster(
    vectors: *const f32,
    n: usize,
    dim: usize,
    distance: f32,
    count: usize,
    labels_out: *mut usize,
    representatives_out: *mut usize,
    num_clusters_out: *mut usize,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_cluster", KjarniErrorCode::Panic, || unsafe {
        if num_clusters_out.is_null()
            || (n > 0
                && (vectors.is_null() || labels_out.is_null() || representatives_out.is_null()))
        {
            return KjarniErrorCode::NullPointer;
        }
        *num_clusters_out = 0;
        let cut = if count == 0 {
            Cut::Distance(distance)
        } else {
            Cut::Count(count)
        };
        if n == 0 {
            // Checks the cut, as for any n.
            return match cluster_flat(&[], 1, cut) {
                Ok(_) => KjarniErrorCode::Ok,
                Err(e) => {
                    set_last_error(e.to_string());
                    KjarniErrorCode::InvalidConfig
                }
            };
        }
        let Some(len) = n.checked_mul(dim) else {
            set_last_error(format!("{n} vectors of {dim} values overflow"));
            return KjarniErrorCode::InvalidConfig;
        };
        let data = std::slice::from_raw_parts(vectors, len);
        match cluster_flat(data, dim, cut) {
            Ok(clusters) => {
                let labels = std::slice::from_raw_parts_mut(labels_out, n);
                let reps = std::slice::from_raw_parts_mut(representatives_out, n);
                for (c, cluster) in clusters.iter().enumerate() {
                    for &m in &cluster.members {
                        labels[m] = c;
                    }
                    reps[c] = cluster.representative;
                }
                *num_clusters_out = clusters.len();
                KjarniErrorCode::Ok
            }
            Err(e) => {
                set_last_error(e.to_string());
                KjarniErrorCode::InvalidConfig
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(
        v: &[f32],
        n: usize,
        dim: usize,
        distance: f32,
        count: usize,
    ) -> (KjarniErrorCode, Vec<usize>, Vec<usize>) {
        let mut labels = vec![usize::MAX; n];
        let mut reps = vec![usize::MAX; n];
        let mut k = 99;
        let code = unsafe {
            kjarni_cluster(
                v.as_ptr(),
                n,
                dim,
                distance,
                count,
                labels.as_mut_ptr(),
                reps.as_mut_ptr(),
                &mut k,
            )
        };
        reps.truncate(k);
        (code, labels, reps)
    }

    /// Two near the x axis and one on y: labels by cluster, largest first.
    #[test]
    fn labels_and_representatives() {
        let v = [0.0, 1.0, 1.0, 0.1, 1.0, 0.0];
        let (code, labels, reps) = run(&v, 3, 2, 0.3, 0);
        assert_eq!(code, KjarniErrorCode::Ok);
        assert_eq!(labels, [1, 0, 0]);
        assert_eq!(reps, [1, 0]);
        let (code, labels, reps) = run(&v, 3, 2, 0.0, 1);
        assert_eq!(code, KjarniErrorCode::Ok);
        assert_eq!(labels, [0, 0, 0]);
        assert_eq!(reps.len(), 1);
    }

    #[test]
    fn no_vectors_are_no_clusters() {
        let mut k = 7;
        let code = unsafe {
            kjarni_cluster(
                std::ptr::null(),
                0,
                0,
                0.3,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut k,
            )
        };
        assert_eq!((code, k), (KjarniErrorCode::Ok, 0));
    }

    #[test]
    fn a_bad_cut_is_an_error_with_a_message() {
        let v = [1.0, 0.0, 0.0, 1.0];
        let (code, _, reps) = run(&v, 2, 2, 0.0, 0);
        assert_eq!(code, KjarniErrorCode::InvalidConfig);
        assert!(reps.is_empty());
        let (code, _, _) = run(&v, 2, 2, 0.3, 3);
        assert_eq!(code, KjarniErrorCode::InvalidConfig);
        let msg = unsafe { std::ffi::CStr::from_ptr(crate::error::kjarni_last_error_message()) }
            .to_string_lossy()
            .into_owned();
        assert!(msg.contains("number of clusters"), "{msg}");
    }

    #[test]
    fn null_outputs_are_refused() {
        let v = [1.0, 0.0];
        let mut k = 0;
        let code = unsafe {
            kjarni_cluster(
                v.as_ptr(),
                1,
                2,
                0.3,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut k,
            )
        };
        assert_eq!(code, KjarniErrorCode::NullPointer);
    }
}
