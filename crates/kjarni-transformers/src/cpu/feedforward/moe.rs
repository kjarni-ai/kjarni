//! Mixture-of-experts feed-forward, as Qwen 3.5's MoE models use it.
//!
//! A router scores every expert for each token; the token goes through its
//! `top_k` best, and their outputs are summed, weighted by the router's softmax
//! renormalized over those `top_k`. A shared expert, scaled by a sigmoid gate
//! of its own, runs on every token and is added on top.

use anyhow::Result;
use ndarray::{Array1, Array2, Array3};
use rayon::prelude::*;

use crate::activations::apply_activation_2d;
use crate::cpu::feedforward::SwiGluFeedForward;
use crate::linear_layer::{LinearLayer, RowInput};

/// Output rows each thread takes at a time on the one-token path.
const ROWS_PER_JOB: usize = 64;

/// An expert every token goes through, scaled by `sigmoid(gate · x)`.
pub struct SharedExpert {
    pub mlp: SwiGluFeedForward,
    /// One weight per hidden unit; `None` adds the expert unscaled.
    pub gate: Option<Array1<f32>>,
}

pub struct MoeFeedForward {
    /// `[num_experts, hidden]`.
    pub router: LinearLayer,
    pub experts: Vec<SwiGluFeedForward>,
    /// How many experts each token goes through.
    pub top_k: usize,
    /// Renormalize the chosen experts' weights to sum to one, as Qwen does.
    pub normalize_top_k: bool,
    pub shared: Option<SharedExpert>,
}

impl MoeFeedForward {
    pub fn forward(&self, hidden: &Array3<f32>) -> Result<Array3<f32>> {
        let (batch, seq, dim) = hidden.dim();
        let x = hidden.view().into_shape_with_order((batch * seq, dim))?;
        let tokens = x.nrows();
        if tokens == 1 {
            let row = x.row(0).to_vec();
            let out = self.forward_one(&row);
            return Ok(Array3::from_shape_vec((batch, seq, dim), out)?);
        }

        let scores = self.router.matmul(&x);
        let routes: Vec<Vec<(usize, f32)>> = scores
            .outer_iter()
            .map(|row| self.route(row.as_slice().expect("router output is contiguous")))
            .collect();

        // Each expert takes its tokens as one batch.
        let mut chosen: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.experts.len()];
        for (token, route) in routes.iter().enumerate() {
            for &(expert, weight) in route {
                chosen[expert].push((token, weight));
            }
        }
        let outputs = self.routed_rows(&x, &chosen);

        let mut out = match &self.shared {
            Some(shared) => {
                let mut y = shared.mlp.forward_2d(&x.to_owned())?;
                if let Some(gate) = &shared.gate {
                    for (mut row, input) in y.outer_iter_mut().zip(x.outer_iter()) {
                        let g = 1.0 / (1.0 + (-input.dot(gate)).exp());
                        row *= g;
                    }
                }
                y
            }
            None => Array2::zeros((tokens, dim)),
        };
        for (expert, y) in outputs {
            let width = y.len() / chosen[expert].len();
            for (&(token, weight), row) in chosen[expert].iter().zip(y.chunks(width)) {
                for (o, v) in out.row_mut(token).iter_mut().zip(row) {
                    *o += weight * v;
                }
            }
        }
        Ok(out.into_shape_with_order((batch, seq, dim))?)
    }

    /// The routed experts' outputs for several tokens: for each expert used,
    /// its tokens' outputs one after another, in the order of `chosen`.
    ///
    /// Each job takes [`ROWS_PER_JOB`] rows of one expert's matrix and runs
    /// them over every token routed to that expert, so the rows are read from
    /// memory once and reused from cache. With 256 experts and eight per token
    /// an expert sees a handful of tokens in a short prompt, too few for a
    /// matrix multiply to pay off, and the experts are many: one dispatch over
    /// all their rows keeps every thread busy.
    fn routed_rows(
        &self,
        x: &ndarray::ArrayView2<f32>,
        chosen: &[Vec<(usize, f32)>],
    ) -> Vec<(usize, Vec<f32>)> {
        let used: Vec<usize> = (0..chosen.len())
            .filter(|&e| !chosen[e].is_empty())
            .collect();
        let x = x.as_standard_layout();
        let dim = x.ncols();
        let inputs: Vec<RowInput> = x
            .as_slice()
            .expect("standard layout")
            .chunks(dim)
            .map(RowInput::new)
            .collect();

        // The rows `first..first + n` of `layer` for each of `tokens`, as
        // `tokens.len()` runs of `n`.
        let rows = |layer: &LinearLayer, inputs: &[&RowInput], first: usize| -> Vec<f32> {
            let n = ROWS_PER_JOB.min(layer.out_features() - first);
            let mut out = vec![0.0; inputs.len() * n];
            for (input, o) in inputs.iter().zip(out.chunks_mut(n)) {
                layer.rows_into(input, first, o);
            }
            out
        };
        // Joins the row runs of one matrix back into one row per token.
        let assemble = |parts: Vec<(usize, Vec<f32>)>, tokens: usize, width: usize| {
            let mut out = vec![0.0; tokens * width];
            for (first, part) in parts {
                let n = part.len() / tokens;
                for (t, run) in part.chunks(n).enumerate() {
                    out[t * width + first..t * width + first + n].copy_from_slice(run);
                }
            }
            out
        };
        let chunks = |width: usize| (0..width).step_by(ROWS_PER_JOB);

        // Gate and up, for every expert used, in one dispatch.
        let token_inputs: Vec<Vec<&RowInput>> = used
            .iter()
            .map(|&e| chosen[e].iter().map(|&(t, _)| &inputs[t]).collect())
            .collect();
        let jobs: Vec<(usize, bool, usize)> = used
            .iter()
            .enumerate()
            .flat_map(|(u, &e)| {
                let inter = self.experts[e].gate.out_features();
                chunks(inter).flat_map(move |first| [(u, false, first), (u, true, first)])
            })
            .collect();
        let parts: Vec<(usize, bool, usize, Vec<f32>)> = jobs
            .into_par_iter()
            .map(|(u, is_up, first)| {
                let m = &self.experts[used[u]];
                let layer = if is_up { &m.up } else { &m.gate };
                (u, is_up, first, rows(layer, &token_inputs[u], first))
            })
            .collect();
        let mut gate_parts: Vec<Vec<(usize, Vec<f32>)>> = vec![Vec::new(); used.len()];
        let mut up_parts: Vec<Vec<(usize, Vec<f32>)>> = vec![Vec::new(); used.len()];
        for (u, is_up, first, part) in parts {
            if is_up {
                &mut up_parts[u]
            } else {
                &mut gate_parts[u]
            }
            .push((first, part));
        }

        // silu(gate) * up, one row per token of each expert.
        let hidden: Vec<Vec<f32>> = used
            .iter()
            .enumerate()
            .zip(gate_parts.into_iter().zip(up_parts))
            .map(|((u, &e), (g, up))| {
                let m = &self.experts[e];
                let (tokens, inter) = (token_inputs[u].len(), m.gate.out_features());
                let g = assemble(g, tokens, inter);
                let up = assemble(up, tokens, inter);
                let mut g = Array2::from_shape_vec((tokens, inter), g).expect("tokens by inter");
                apply_activation_2d(&mut g, m.activation);
                let mut h = g.into_raw_vec_and_offset().0;
                h.iter_mut().zip(&up).for_each(|(h, u)| *h *= u);
                h
            })
            .collect();

        // Down, for every expert used, in one dispatch.
        let hidden_inputs: Vec<Vec<RowInput>> = used
            .iter()
            .zip(&hidden)
            .map(|(&e, h)| {
                h.chunks(self.experts[e].gate.out_features())
                    .map(RowInput::new)
                    .collect()
            })
            .collect();
        let hidden_refs: Vec<Vec<&RowInput>> =
            hidden_inputs.iter().map(|v| v.iter().collect()).collect();
        let jobs: Vec<(usize, usize)> = used
            .iter()
            .enumerate()
            .flat_map(|(u, &e)| chunks(self.experts[e].down.out_features()).map(move |f| (u, f)))
            .collect();
        let parts: Vec<(usize, usize, Vec<f32>)> = jobs
            .into_par_iter()
            .map(|(u, first)| {
                (
                    u,
                    first,
                    rows(&self.experts[used[u]].down, &hidden_refs[u], first),
                )
            })
            .collect();
        let mut down_parts: Vec<Vec<(usize, Vec<f32>)>> = vec![Vec::new(); used.len()];
        for (u, first, part) in parts {
            down_parts[u].push((first, part));
        }
        used.iter()
            .enumerate()
            .zip(down_parts)
            .map(|((u, &e), parts)| {
                let width = self.experts[e].down.out_features();
                (e, assemble(parts, token_inputs[u].len(), width))
            })
            .collect()
    }

    /// One token. Its experts are small, eight 512-row matrices a layer in
    /// Qwen3.5-35B-A3B, so rather than spread each over the threads in turn,
    /// every expert's gate and up rows go out in one dispatch and every down
    /// row in a second.
    fn forward_one(&self, x: &[f32]) -> Vec<f32> {
        let scores = self
            .router
            .matmul(&ndarray::ArrayView2::from_shape((1, x.len()), x).expect("one row"));
        let mut members: Vec<(&SwiGluFeedForward, f32)> = self
            .route(scores.as_slice().expect("router output is contiguous"))
            .into_iter()
            .map(|(e, w)| (&self.experts[e], w))
            .collect();
        if let Some(shared) = &self.shared {
            let scale = shared.gate.as_ref().map_or(1.0, |g| {
                let s: f32 = g.iter().zip(x).map(|(g, x)| g * x).sum();
                1.0 / (1.0 + (-s).exp())
            });
            members.push((&shared.mlp, scale));
        }

        let input = RowInput::new(x);
        let mut gate: Vec<Vec<f32>> = members
            .iter()
            .map(|(m, _)| vec![0.0; m.gate.out_features()])
            .collect();
        let mut up: Vec<Vec<f32>> = members
            .iter()
            .map(|(m, _)| vec![0.0; m.up.out_features()])
            .collect();
        let mut jobs: Vec<(&LinearLayer, usize, &mut [f32])> = Vec::new();
        for ((m, _), (g, u)) in members.iter().zip(gate.iter_mut().zip(up.iter_mut())) {
            for (layer, out) in [(&m.gate, g), (&m.up, u)] {
                for (i, chunk) in out.chunks_mut(ROWS_PER_JOB).enumerate() {
                    jobs.push((layer, i * ROWS_PER_JOB, chunk));
                }
            }
        }
        jobs.into_par_iter()
            .for_each(|(layer, first, out)| layer.rows_into(&input, first, out));

        // silu(gate) * up, per member.
        let hidden: Vec<Vec<f32>> = members
            .iter()
            .zip(gate.into_iter().zip(up))
            .map(|((m, _), (g, u))| {
                let mut g = Array2::from_shape_vec((1, g.len()), g).expect("one row");
                apply_activation_2d(&mut g, m.activation);
                let mut h = g.into_raw_vec_and_offset().0;
                h.iter_mut().zip(&u).for_each(|(h, u)| *h *= u);
                h
            })
            .collect();

        let inputs: Vec<RowInput> = hidden.iter().map(|h| RowInput::new(h)).collect();
        let mut down: Vec<Vec<f32>> = members
            .iter()
            .map(|(m, _)| vec![0.0; m.down.out_features()])
            .collect();
        let mut jobs: Vec<(&LinearLayer, &RowInput, usize, &mut [f32])> = Vec::new();
        for (((m, _), input), out) in members.iter().zip(&inputs).zip(down.iter_mut()) {
            for (i, chunk) in out.chunks_mut(ROWS_PER_JOB).enumerate() {
                jobs.push((&m.down, input, i * ROWS_PER_JOB, chunk));
            }
        }
        jobs.into_par_iter()
            .for_each(|(layer, input, first, out)| layer.rows_into(input, first, out));

        let mut out = vec![0.0; x.len()];
        for ((_, weight), y) in members.iter().zip(&down) {
            out.iter_mut().zip(y).for_each(|(o, y)| *o += weight * y);
        }
        out
    }

    /// The `top_k` experts for one token's router scores, best first, with
    /// their weights.
    pub fn route(&self, scores: &[f32]) -> Vec<(usize, f32)> {
        route(scores, self.top_k, self.normalize_top_k)
    }
}

/// The `top_k` experts for one token's router scores, best first, with their
/// weights: the softmax over all experts, renormalized over the `top_k` when
/// `normalize`. Ties go to the lower index.
pub fn route(scores: &[f32], top_k: usize, normalize: bool) -> Vec<(usize, f32)> {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
    let total: f32 = exp.iter().sum();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| exp[b].total_cmp(&exp[a]).then(a.cmp(&b)));
    order.truncate(top_k);
    let picked: f32 = order.iter().map(|&e| exp[e]).sum();
    let scale = if normalize { picked } else { total };
    order.into_iter().map(|e| (e, exp[e] / scale)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::activations::Activation;

    fn expert(scale: f32) -> SwiGluFeedForward {
        let eye =
            |n: usize| Array2::from_shape_fn((n, n), |(i, j)| if i == j { scale } else { 0.0 });
        SwiGluFeedForward::new(
            LinearLayer::new_f32(eye(2), None),
            LinearLayer::new_f32(eye(2), None),
            LinearLayer::new_f32(eye(2), None),
            Activation::SilU,
        )
    }

    fn moe(router: [[f32; 2]; 3], top_k: usize, shared: Option<SharedExpert>) -> MoeFeedForward {
        MoeFeedForward {
            router: LinearLayer::new_f32(
                Array2::from_shape_fn((3, 2), |(i, j)| router[i][j]),
                None,
            ),
            experts: vec![expert(1.0), expert(2.0), expert(3.0)],
            top_k,
            normalize_top_k: true,
            shared,
        }
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    #[test]
    fn routing_takes_the_best_experts_and_renormalizes_their_weights() {
        let m = moe([[0.0; 2]; 3], 2, None);
        // softmax of [1, 3, 2] is [0.090, 0.665, 0.245]; the top two renormalized
        // are 0.665 / 0.910 and 0.245 / 0.910.
        let route = m.route(&[1.0, 3.0, 2.0]);
        assert_eq!(route.iter().map(|r| r.0).collect::<Vec<_>>(), [1, 2]);
        assert!((route[0].1 - 0.731_058_6).abs() < 1e-6, "{route:?}");
        assert!((route[1].1 - 0.268_941_4).abs() < 1e-6, "{route:?}");
        // Without renormalizing, the softmax over all experts.
        let all = MoeFeedForward {
            normalize_top_k: false,
            ..m
        };
        assert!((all.route(&[1.0, 3.0, 2.0])[0].1 - 0.665_240_9).abs() < 1e-6);
        // Ties go to the lower index.
        let tie = moe([[0.0; 2]; 3], 1, None);
        assert_eq!(tie.route(&[0.5, 0.5, 0.5])[0].0, 0);
    }

    /// The one-token path and the batched one agree.
    #[test]
    fn one_token_matches_the_same_token_in_a_batch() {
        let shared = SharedExpert {
            mlp: expert(0.5),
            gate: Some(Array1::from(vec![0.3, -0.2])),
        };
        let m = moe([[1.0, -2.0], [0.5, 0.5], [-1.0, 2.0]], 2, Some(shared));
        let x = Array3::from_shape_vec((1, 2, 2), vec![0.7, -0.4, 0.1, 0.9]).unwrap();
        let both = m.forward(&x).unwrap();
        for t in 0..2 {
            let one = m
                .forward(&x.slice(ndarray::s![.., t..t + 1, ..]).to_owned())
                .unwrap();
            for d in 0..2 {
                let (a, b) = (one[[0, 0, d]], both[[0, t, d]]);
                assert!(
                    (a - b).abs() <= 1e-5 * b.abs().max(1.0),
                    "{one:?} vs {both:?}"
                );
            }
        }
    }

    #[test]
    fn each_token_gets_its_own_experts_plus_the_gated_shared_one() {
        // Every matrix of expert e is s = e + 1 times the identity, so on each
        // unit it computes s * silu(s * x) * s * x. Token 0 points along unit 0,
        // which the router sends to expert 0; token 1 along unit 1, to expert 2.
        let router = [[10.0, 0.0], [0.0, 0.0], [0.0, 10.0]];
        let shared = SharedExpert {
            mlp: expert(1.0),
            gate: Some(Array1::from(vec![0.0, 0.0])),
        };
        let m = moe(router, 1, Some(shared));
        let x = Array3::from_shape_vec((1, 2, 2), vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let y = m.forward(&x).unwrap();
        let through = |s: f32, v: f32| s * silu(s * v) * s * v;
        // Token 0: expert 0 with weight 1, plus the shared expert at sigmoid(0) = 0.5.
        let t0 = through(1.0, 1.0) + 0.5 * through(1.0, 1.0);
        // Token 1: expert 2.
        let t1 = through(3.0, 1.0) + 0.5 * through(1.0, 1.0);
        assert!((y[[0, 0, 0]] - t0).abs() < 1e-5, "{y:?}");
        assert!(y[[0, 0, 1]].abs() < 1e-6);
        assert!((y[[0, 1, 1]] - t1).abs() < 1e-5, "{y:?}");
        assert!(y[[0, 1, 0]].abs() < 1e-6);
    }

    /// Experts wider than a job's rows, in widths that leave partial chunks,
    /// and more tokens than experts, against the same arithmetic in f64.
    #[test]
    fn many_tokens_through_wide_experts_match_an_f64_reference() {
        let (hidden, inter, experts, tokens) = (150, 130, 6, 37);
        let value = |seed: usize, i: usize, j: usize| {
            (((seed * 7919 + i * 131 + j * 17) % 997) as f32 / 997.0 - 0.5) * 0.4
        };
        let matrix = |seed: usize, rows: usize, cols: usize| {
            Array2::from_shape_fn((rows, cols), |(i, j)| value(seed, i, j))
        };
        let swiglu = |e: usize| {
            SwiGluFeedForward::new(
                LinearLayer::new_f32(matrix(3 * e + 1, inter, hidden), None),
                LinearLayer::new_f32(matrix(3 * e + 2, inter, hidden), None),
                LinearLayer::new_f32(matrix(3 * e + 3, hidden, inter), None),
                Activation::SilU,
            )
        };
        let gate: Array1<f32> = (0..hidden).map(|j| value(99, 0, j)).collect();
        let m = MoeFeedForward {
            router: LinearLayer::new_f32(matrix(50, experts, hidden), None),
            experts: (0..experts).map(swiglu).collect(),
            top_k: 2,
            normalize_top_k: true,
            shared: Some(SharedExpert {
                mlp: swiglu(experts),
                gate: Some(gate.clone()),
            }),
        };
        let x = Array3::from_shape_fn((1, tokens, hidden), |(_, t, j)| value(7, t, j) * 5.0);
        let got = m.forward(&x).unwrap();

        let ffn = |mlp: &SwiGluFeedForward, v: &[f64]| -> Vec<f64> {
            let w = |l: &LinearLayer| match &l.data {
                crate::linear_layer::LinearData::F32(w) => w.clone(),
                _ => unreachable!(),
            };
            let (g, u, d) = (w(&mlp.gate), w(&mlp.up), w(&mlp.down));
            let dot = |row: ndarray::ArrayView1<f32>, v: &[f64]| -> f64 {
                row.iter().zip(v).map(|(a, b)| *a as f64 * b).sum()
            };
            let h: Vec<f64> = (0..inter)
                .map(|i| {
                    let a = dot(g.row(i), v);
                    a / (1.0 + (-a).exp()) * dot(u.row(i), v)
                })
                .collect();
            (0..hidden).map(|o| dot(d.row(o), &h)).collect()
        };
        let mut routed = 0;
        for t in 0..tokens {
            let v: Vec<f64> = x
                .slice(ndarray::s![0, t, ..])
                .iter()
                .map(|&a| a as f64)
                .collect();
            let row = x.slice(ndarray::s![0, t..t + 1, ..]);
            let scores = m.router.matmul(&row.view());
            let route = m.route(scores.as_slice().unwrap());
            routed += route.len();
            let mut want = vec![0f64; hidden];
            for (e, weight) in route {
                for (w, y) in want.iter_mut().zip(ffn(&m.experts[e], &v)) {
                    *w += weight as f64 * y;
                }
            }
            let g: f64 = gate.iter().zip(&v).map(|(a, b)| *a as f64 * b).sum();
            let scale = 1.0 / (1.0 + (-g).exp());
            for (w, y) in want
                .iter_mut()
                .zip(ffn(&m.shared.as_ref().unwrap().mlp, &v))
            {
                *w += scale * y;
            }
            for (d, w) in want.iter().enumerate() {
                let g = got[[0, t, d]] as f64;
                assert!(
                    (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                    "token {t} unit {d}: {g} vs {w}"
                );
            }
        }
        assert_eq!(routed, 2 * tokens);
    }
}
