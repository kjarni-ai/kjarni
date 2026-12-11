//! Times prompt-sized linear layers (hundreds to thousands of rows) at decoder
//! shapes: BF16 through the tiled GEMM and the blocked kernel, and the same
//! weights as F32 through LinearLayer, which is the ceiling to aim for.
//!
//! cargo run --release -p kjarni-transformers --example prefill_gemm_bench
//! MS=256,512 SHAPES=name:out:in,... to change the sizes, GRID=mb:nb:kc,... to
//! also time other block sizes.
use half::bf16;
use kjarni_transformers::cpu::ops::matmul as mm;
use kjarni_transformers::linear_layer::LinearLayer;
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
            ("qwen0.5b-up".into(), 4864, 896),
            ("qwen0.5b-down".into(), 896, 4864),
            ("llama1b-up".into(), 8192, 2048),
            ("llama1b-down".into(), 2048, 8192),
            ("qwen1.5b-qkv".into(), 1536, 1536),
        ]);
    let ms: Vec<usize> = std::env::var("MS")
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![256, 512, 1024, 2048]);

    for (name, n, k) in shapes {
        let w = Array2::from_shape_fn((n, k), |(i, j)| {
            bf16::from_f32(((i * 7 + j * 13) % 61) as f32 / 61.0 - 0.5)
        });
        let wf = w.mapv(|x| x.to_f32());
        let f32_layer = LinearLayer::new_f32(wf, None);
        let ws = w.as_slice().unwrap();
        println!(
            "{name} ({n}x{k})\n     m    tiled  blocked      f32   (ms)   blocked GFLOP/s  f32 GFLOP/s"
        );
        for &m in &ms {
            let a = Array2::from_shape_fn((m, k), |(i, j)| ((i * 3 + j) % 17) as f32 / 17.0 - 0.5);
            let tiled = median_ms(|| {
                std::hint::black_box(mm::matmul_2d_dequant_tiled(&a.view(), n, None, |r, out| {
                    for (o, x) in out.iter_mut().zip(&ws[r * k..(r + 1) * k]) {
                        *o = x.to_f32();
                    }
                }));
            });
            let blk = |mb, nb, kc| {
                median_ms(|| {
                    std::hint::black_box(mm::matmul_2d_bf16_blocked_with(
                        &a.view(),
                        &w.view(),
                        None,
                        mb,
                        nb,
                        kc,
                    ));
                })
            };
            if let Ok(grid) = std::env::var("GRID") {
                for cfg in grid.split(',') {
                    let v: Vec<usize> = cfg.split(':').map(|x| x.parse().unwrap()).collect();
                    println!(
                        "        blocked {}x{}x{}: {:.2} ms",
                        v[0],
                        v[1],
                        v[2],
                        blk(v[0], v[1], v[2])
                    );
                }
            }
            let blocked = median_ms(|| {
                std::hint::black_box(mm::matmul_2d_bf16_blocked(&a.view(), &w.view(), None));
            });
            let f32 = median_ms(|| {
                std::hint::black_box(f32_layer.matmul(&a.view()));
            });
            let gf = |ms: f64| 2.0 * (m * n * k) as f64 / ms / 1e6;
            println!(
                "{m:6} {tiled:8.2} {blocked:8.2} {f32:8.2}          {:8.0}     {:8.0}",
                gf(blocked),
                gf(f32)
            );
        }
    }
}
