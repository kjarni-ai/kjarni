//! Benchmarks `cluster_flat` on 5,000 normalized 384-d vectors.
//!
//! cargo run --release -p kjarni-search --example cluster_bench
//! VECTORS=5000 DIM=384 ROUNDS=5 to adjust parameters.

use std::time::Instant;

use kjarni_search::cluster::{Cut, cluster_flat};

fn make_embeddings(n: usize, dim: usize, centers: usize) -> Vec<f32> {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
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
        let mut norm_sq = 0.0f32;
        let start = data.len();
        for &b in base {
            let v = b + 0.25 * next_f32();
            norm_sq += v * v;
            data.push(v);
        }
        let inv = 1.0 / norm_sq.sqrt();
        for x in &mut data[start..start + dim] {
            *x *= inv;
        }
    }
    data
}

fn median_ms(rounds: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut times: Vec<f64> = (0..rounds)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() {
    let n: usize = std::env::var("VECTORS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5000);
    let dim: usize = std::env::var("DIM")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(384);
    let rounds: usize = std::env::var("ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    let data = make_embeddings(n, dim, 50);

    let dist_ms = median_ms(rounds, || {
        let clusters = cluster_flat(&data, dim, Cut::Distance(0.5)).unwrap();
        std::hint::black_box(clusters.len());
    });
    let count_ms = median_ms(rounds, || {
        let clusters = cluster_flat(&data, dim, Cut::Count(20)).unwrap();
        std::hint::black_box(clusters.len());
    });

    println!(
        "cluster_flat(n={n}, dim={dim}): distance=0.5 -> {dist_ms:.1} ms, count=20 -> {count_ms:.1} ms"
    );
}
