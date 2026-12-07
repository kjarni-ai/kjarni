//! Times a BF16 linear layer at decoder shapes for a few input rows, through
//! the one-row kernel, the blocked kernel and the tiled GEMM.
//!
//! cargo run --release -p kjarni-transformers --example bf16_rows_bench
use half::bf16;
use kjarni_transformers::cpu::ops::matmul as mm;
use ndarray::Array2;
use std::time::Instant;

fn median_ms(mut f: impl FnMut()) -> f64 {
    f();
    let mut t: Vec<f64> = (0..15)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

fn main() {
    // (name, out, in): Qwen2.5-0.5B and Llama 3.2 1B feed-forward shapes.
    let shapes = [
        ("qwen0.5b up", 4864, 896),
        ("qwen0.5b down", 896, 4864),
        ("llama1b up", 8192, 2048),
        ("llama1b down", 2048, 8192),
    ];
    // SHAPES=name:out:in,... replaces the list, e.g. for a larger model's widths.
    let custom: Vec<(String, usize, usize)> = std::env::var("SHAPES")
        .map(|v| {
            v.split(',')
                .map(|s| {
                    let p: Vec<&str> = s.split(':').collect();
                    (
                        p[0].to_string(),
                        p[1].parse().unwrap(),
                        p[2].parse().unwrap(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let shapes: Vec<(String, usize, usize)> = if custom.is_empty() {
        shapes
            .iter()
            .map(|(a, n, k)| (a.to_string(), *n, *k))
            .collect()
    } else {
        custom
    };
    for (name, n, k) in shapes {
        let w = Array2::from_shape_fn((n, k), |(i, j)| {
            bf16::from_f32(((i * 7 + j * 13) % 61) as f32 / 61.0 - 0.5)
        });
        println!("{name} ({n}x{k})\n   m   per-row  blocked    tiled  (ms)");
        let ms: Vec<usize> = std::env::var("MS")
            .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
            .unwrap_or(vec![1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128]);
        for m in ms {
            let a = Array2::from_shape_fn((m, k), |(i, j)| ((i * 3 + j) % 17) as f32 / 17.0 - 0.5);
            let per_row = median_ms(|| {
                std::hint::black_box(mm::matmul_2d_cpu_bf16(&a.view(), &w.view()));
            });
            let ws = w.as_slice().unwrap();
            let tiled = median_ms(|| {
                std::hint::black_box(mm::matmul_2d_dequant_tiled(&a.view(), n, None, |r, out| {
                    for (o, x) in out.iter_mut().zip(&ws[r * k..(r + 1) * k]) {
                        *o = x.to_f32();
                    }
                }));
            });
            let blocked = median_ms(|| {
                std::hint::black_box(mm::matmul_2d_bf16_blocked(&a.view(), &w.view(), None));
            });
            println!("{m:4} {per_row:9.3} {blocked:8.3} {tiled:8.3}");
        }
    }
}
