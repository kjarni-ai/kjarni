//! Times f32 linear layers at encoder and decoder shapes through the three
//! multi-row kernels: the column-parallel 4x3 tile, the blocked kernel and
//! faer, to place the switches between them in `LinearLayer`.
//!
//! cargo run --release -p kjarni-transformers --example f32_prefill_bench
//! MS=2,16,256 SHAPES=name:out:in,... to change the sizes.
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
            ("minilm-qkv".into(), 384, 384),
            ("minilm-up".into(), 1536, 384),
            ("minilm-down".into(), 384, 1536),
            ("bert-up".into(), 3072, 768),
            ("bert-down".into(), 768, 3072),
            ("bge-m3-qkv".into(), 1024, 1024),
            ("bge-m3-up".into(), 4096, 1024),
            ("bge-m3-down".into(), 1024, 4096),
            ("qwen0.5b-up".into(), 4864, 896),
            ("qwen0.5b-down".into(), 896, 4864),
            ("llama1b-up".into(), 8192, 2048),
            ("llama1b-down".into(), 2048, 8192),
        ]);
    let ms: Vec<usize> = std::env::var("MS")
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![2, 8, 32, 64, 128, 256, 511, 1024]);
    for (name, n, k) in shapes {
        let w = Array2::from_shape_fn((n, k), |(i, j)| ((i * 7 + j * 13) % 61) as f32 / 61.0 - 0.5);
        println!("{name} ({n}x{k})   ms: tile43 / blocked / faer");
        for &m in &ms {
            let a = Array2::from_shape_fn((m, k), |(i, j)| ((i * 3 + j) % 17) as f32 / 17.0 - 0.5);
            let mut out = Array2::<f32>::zeros((m, n));
            let t =
                median_ms(|| mm::matmul_2d_f32_tile43_par_n(&a.view(), &w.view(), None, &mut out));
            let b = median_ms(|| {
                mm::matmul_2d_f32_blocked_noalloc(&a.view(), &w.view(), None, &mut out)
            });
            let f =
                median_ms(|| mm::matmul_2d_f32_faer_noalloc(&a.view(), &w.view(), None, &mut out));
            let best = if b <= t.min(f) {
                "blocked"
            } else if t <= f {
                "tile43"
            } else {
                "faer"
            };
            println!("  m={m:<5} {t:8.3} / {b:8.3} / {f:8.3}   {best}");
        }
    }
}
