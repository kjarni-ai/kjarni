//! Times prompt-sized linear layers with quantized weights: the tiled path
//! (whole tiles dequantized, then faer) against the blocked one (blocks
//! dequantized into cache, then the f32 row kernel).
//!
//! cargo run --release -p kjarni-transformers --example quant_prefill_bench
//! MS=16,64,256 SHAPES=name:out:in,... to change the sizes.
use half::f16;
use kjarni_transformers::cpu::kernels::q_common::{BlockQ4_K, BlockQ6_K, BlockQ8_0};
use kjarni_transformers::cpu::ops::matmul as mm;
use ndarray::Array2;
use std::time::Instant;

fn median_ms(mut f: impl FnMut()) -> f64 {
    f();
    let mut t: Vec<f64> = (0..9)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

fn byte(i: usize) -> u8 {
    ((i.wrapping_mul(2654435761) >> 7) & 0xFF) as u8
}

fn main() {
    let shapes: Vec<(String, usize, usize)> = std::env::var("SHAPES")
        .map(|s| {
            s.split(',')
                .map(|e| {
                    let p: Vec<&str> = e.split(':').collect();
                    (
                        p[0].to_string(),
                        p[1].parse().unwrap(),
                        p[2].parse().unwrap(),
                    )
                })
                .collect()
        })
        .unwrap_or(vec![
            ("qwen0.5b-qkv".into(), 1152, 896),
            ("qwen0.5b-up".into(), 4864, 896),
            ("qwen0.5b-down".into(), 896, 4864),
            ("llama1b-up".into(), 8192, 2048),
            ("llama1b-down".into(), 2048, 8192),
            ("llama3b-o".into(), 3072, 3072),
        ]);
    let ms: Vec<usize> = std::env::var("MS")
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![16, 64, 256, 512, 2048]);

    for (name, n, k) in shapes {
        // K-quants need `k` in whole 256-value blocks; llama.cpp stores other
        // widths in another type.
        let q4: Vec<BlockQ4_K> = (0..n * k / 256)
            .map(|b| BlockQ4_K {
                d: f16::from_f32(0.01),
                dmin: f16::from_f32(0.005),
                scales: std::array::from_fn(|i| byte(b * 12 + i)),
                qs: std::array::from_fn(|i| byte(b * 1000 + i)),
            })
            .collect();
        let q6: Vec<BlockQ6_K> = (0..n * k / 256)
            .map(|b| BlockQ6_K {
                ql: std::array::from_fn(|i| byte(b * 300 + i)),
                qh: std::array::from_fn(|i| byte(b * 300 + 128 + i)),
                scales: std::array::from_fn(|i| (byte(b * 16 + i) % 64) as i8 - 32),
                d: f16::from_f32(0.002),
            })
            .collect();
        let q8: Vec<BlockQ8_0> = (0..n * k / 32)
            .map(|b| BlockQ8_0 {
                d: f16::from_f32(0.01),
                qs: std::array::from_fn(|i| byte(b * 40 + i) as i8),
            })
            .collect();
        println!("{name} ({n}x{k})   ms: tiled / blocked");
        for &m in &ms {
            let a = Array2::from_shape_fn((m, k), |(i, j)| ((i * 3 + j) % 17) as f32 / 17.0 - 0.5);
            let row =
                |label: &str, t: f64, b: f64| format!("{label} {t:7.2} / {b:7.2} ({:.2}x)", t / b);
            let time = |f: &dyn Fn() -> Array2<f32>| median_ms(|| drop(std::hint::black_box(f())));
            let mut line = format!("  m={m:<5}");
            if k % 256 == 0 {
                let t = time(&|| mm::matmul_2d_dequant_tiled_blocks(&a.view(), &q4, n, None));
                let b = time(&|| mm::matmul_2d_dequant_blocked(&a.view(), &q4, n, None));
                line += &format!(" {}  ", row("Q4_K", t, b));
                let t = time(&|| mm::matmul_2d_dequant_tiled_blocks(&a.view(), &q6, n, None));
                let b = time(&|| mm::matmul_2d_dequant_blocked(&a.view(), &q6, n, None));
                line += &format!(" {}  ", row("Q6_K", t, b));
            }
            let t = time(&|| mm::matmul_2d_dequant_tiled_blocks(&a.view(), &q8, n, None));
            let b = time(&|| mm::matmul_2d_dequant_blocked(&a.view(), &q8, n, None));
            line += &format!(" {}", row("Q8_0", t, b));
            println!("{line}");
        }
    }
}
