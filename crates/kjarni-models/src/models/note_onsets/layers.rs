//! The onset network's layers, on rows of `[frequency, channels]` per frame.

use anyhow::{Context, Result, ensure};
use kjarni_transformers::{linear_layer::LinearLayer, tensor::CpuTensor, weights::ModelWeights};
use ndarray::{Array1, Array2, ArrayView2, s};

/// What the two-dimensional batch normalisations add to the variance: the
/// original code passes its momentum, 0.01, where PyTorch takes this, and the
/// weights are trained with it.
pub const EPS_2D: f32 = 0.01;
/// What the one after the linear layer adds, PyTorch's default.
const EPS_1D: f32 = 1e-5;

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A batch normalisation with its running statistics, as a scale and a shift.
pub fn norm(
    weights: &ModelWeights,
    name: &str,
    size: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let get = |part: &str| -> Result<Array1<f32>> {
        let a = weights.get_array1(&format!("{name}.{part}"))?;
        ensure!(
            a.len() == size,
            "{name}.{part} has {} values, expected {size}",
            a.len()
        );
        Ok(a)
    };
    let (mean, var) = (get("running_mean")?, get("running_var")?);
    let scale = get("weight")? / var.mapv(|v| (v + eps).sqrt());
    let shift = get("bias")? - &scale * &mean;
    Ok((scale.to_vec(), shift.to_vec()))
}

pub fn linear(weights: &ModelWeights, name: &str) -> Result<LinearLayer> {
    let w = weights
        .get_array2(&format!("{name}.weight"))
        .with_context(|| format!("loading {name}"))?;
    let b = weights.get_array1(&format!("{name}.bias"))?;
    ensure!(b.len() == w.nrows(), "{name}.bias has {} values", b.len());
    Ok(LinearLayer::new_f32(w, Some(b)))
}

/// Frequencies [`Conv`] computes together, and the products it takes for them.
const TILE: usize = 4;
const POINTS: usize = 6;

/// A 3×3 convolution padded by one, its batch normalisation folded in, then
/// ReLU.
///
/// Across frequency it is Winograd's F(4, 3): four outputs from six products
/// of transformed inputs and weights rather than from twelve, which halves
/// the multiplications. Across time it is the plain sum over three frames.
struct Conv {
    /// For each point, `[out, 3 time · in]`.
    points: Vec<LinearLayer>,
    shift: Vec<f32>,
    inputs: usize,
    outputs: usize,
}

impl Conv {
    fn load(weights: &ModelWeights, block: &str, i: usize) -> Result<Self> {
        let name = format!("{block}.conv{i}.weight");
        let CpuTensor::F32(w) = weights.get_typed_tensor(&name)? else {
            anyhow::bail!("{name} is not f32");
        };
        let &[outputs, inputs, 3, 3] = w.shape() else {
            anyhow::bail!("{name} is {:?}, expected [out, in, 3, 3]", w.shape());
        };
        let (scale, shift) = norm(weights, &format!("{block}.bn{i}"), outputs, EPS_2D)?;
        const G: [[f32; 3]; POINTS] = [
            [1.0 / 4.0, 0.0, 0.0],
            [-1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0],
            [-1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0],
            [1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0],
            [1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0],
            [0.0, 0.0, 1.0],
        ];
        let points = G
            .iter()
            .map(|g| {
                let matrix = Array2::from_shape_fn((outputs, 3 * inputs), |(o, j)| {
                    let taps = (0..3).map(|b| g[b] * w[[o, j % inputs, j / inputs, b]]);
                    taps.sum::<f32>() * scale[o]
                });
                LinearLayer::new_f32(matrix, None)
            })
            .collect();
        Ok(Self {
            points,
            shift,
            inputs,
            outputs,
        })
    }

    /// Adds a frame of `[freqs, inputs]`, transformed to
    /// `[points, tiles, inputs]`, to `rows`.
    fn transform(&self, frame: &[f32], tiles: usize, rows: &mut Vec<f32>) {
        let c = self.inputs;
        // The padding column, the frequencies, and zeros to the last tile's end.
        let mut padded = vec![0.0f32; (tiles * TILE + 2) * c];
        padded[c..c + frame.len()].copy_from_slice(frame);
        let start = rows.len();
        rows.resize(start + POINTS * tiles * c, 0.0);
        let out = &mut rows[start..];
        for tile in 0..tiles {
            let x = |i: usize| &padded[(tile * TILE + i) * c..][..c];
            let (x0, x1, x2, x3, x4, x5) = (x(0), x(1), x(2), x(3), x(4), x(5));
            let mut points = out.chunks_exact_mut(tiles * c);
            let mut point = || &mut points.next().expect("six points")[tile * c..][..c];
            fill(point(), |i| 4.0 * x0[i] - 5.0 * x2[i] + x4[i]);
            fill(point(), |i| x4[i] - 4.0 * x2[i] + (x3[i] - 4.0 * x1[i]));
            fill(point(), |i| x4[i] - 4.0 * x2[i] - (x3[i] - 4.0 * x1[i]));
            fill(point(), |i| x4[i] - x2[i] + 2.0 * (x3[i] - x1[i]));
            fill(point(), |i| x4[i] - x2[i] - 2.0 * (x3[i] - x1[i]));
            fill(point(), |i| 4.0 * x1[i] - 5.0 * x3[i] + x5[i]);
        }
    }

    /// `x` holds whole frames of `[freqs, inputs]`, following those in
    /// `before`. Returns every frame whose next frame is known, which is all
    /// of them if `last`, when silence follows.
    fn forward(&self, before: &mut Vec<f32>, x: &[f32], freqs: usize, last: bool) -> Vec<f32> {
        let (c, n) = (self.inputs, self.outputs);
        let tiles = freqs.div_ceil(TILE);
        let row = POINTS * tiles * c;
        if before.is_empty() {
            before.resize(row, 0.0);
        }
        let mut rows = std::mem::take(before);
        for frame in x.chunks_exact(freqs * c) {
            self.transform(frame, tiles, &mut rows);
        }
        if last {
            rows.resize(rows.len() + row, 0.0);
        }
        let frames = (rows.len() / row).saturating_sub(2);
        let mut out = Vec::new();
        if frames > 0 {
            let products: Vec<Vec<f32>> = (0..POINTS)
                .map(|p| {
                    let mut patches = Vec::with_capacity(frames * tiles * 3 * c);
                    for t in 0..frames {
                        for tile in 0..tiles {
                            for a in 0..3 {
                                let at = (t + a) * row + (p * tiles + tile) * c;
                                patches.extend_from_slice(&rows[at..][..c]);
                            }
                        }
                    }
                    let patches = Array2::from_shape_vec((frames * tiles, 3 * c), patches)
                        .expect("whole patches");
                    let product = self.points[p].matmul(&patches.view());
                    product.into_raw_vec_and_offset().0
                })
                .collect();
            out = vec![0.0f32; frames * freqs * n];
            let mut tile_out = vec![0.0f32; TILE * n];
            for t in 0..frames {
                for tile in 0..tiles {
                    let y = |p: usize| &products[p][(t * tiles + tile) * n..][..n];
                    let (y0, y1, y2, y3, y4, y5) = (y(0), y(1), y(2), y(3), y(4), y(5));
                    let b = &self.shift[..n];
                    let (o0, rest) = tile_out.split_at_mut(n);
                    let (o1, rest) = rest.split_at_mut(n);
                    let (o2, o3) = rest.split_at_mut(n);
                    for i in 0..n {
                        let (sum, dif) = (y1[i] + y2[i], y1[i] - y2[i]);
                        let (far, skew) = (y3[i] + y4[i], y3[i] - y4[i]);
                        o0[i] = (y0[i] + sum + far + b[i]).max(0.0);
                        o1[i] = (dif + 2.0 * skew + b[i]).max(0.0);
                        o2[i] = (sum + 4.0 * far + b[i]).max(0.0);
                        o3[i] = (dif + 8.0 * skew + y5[i] + b[i]).max(0.0);
                    }
                    let first = tile * TILE;
                    let count = TILE.min(freqs - first) * n;
                    out[(t * freqs + first) * n..][..count].copy_from_slice(&tile_out[..count]);
                }
            }
        }
        rows.drain(..frames * row);
        *before = rows;
        out
    }
}

fn fill(row: &mut [f32], f: impl Fn(usize) -> f32) {
    row.iter_mut().enumerate().for_each(|(i, v)| *v = f(i));
}

/// Averages pairs of neighbouring frequencies; an odd last one is dropped.
fn halve(x: &[f32], freqs: usize, channels: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len() / 2);
    for frame in x.chunks_exact(freqs * channels) {
        for pair in frame.chunks_exact(2 * channels) {
            let (a, b) = pair.split_at(channels);
            out.extend(a.iter().zip(b).map(|(a, b)| 0.5 * (a + b)));
        }
    }
    out
}

/// One direction of one layer of `torch.nn.GRU`.
struct Gru {
    /// `[3 · hidden, inputs]`: the reset, update and new gates, with their bias.
    input: LinearLayer,
    /// `[3 · hidden, hidden]`, row-major.
    recurrent: Vec<f32>,
    bias: Vec<f32>,
    inputs: usize,
    hidden: usize,
}

impl Gru {
    fn load(weights: &ModelWeights, name: &str, suffix: &str) -> Result<Self> {
        let w = weights
            .get_array2(&format!("{name}.weight_ih_{suffix}"))
            .with_context(|| format!("loading {name}"))?;
        let r = weights.get_array2(&format!("{name}.weight_hh_{suffix}"))?;
        let b = weights.get_array1(&format!("{name}.bias_ih_{suffix}"))?;
        let rb = weights.get_array1(&format!("{name}.bias_hh_{suffix}"))?;
        let (hidden, inputs) = (r.ncols(), w.ncols());
        ensure!(
            hidden > 0 && [w.nrows(), r.nrows(), b.len(), rb.len()] == [3 * hidden; 4],
            "{name}'s {suffix} weights are {:?} and {:?}",
            w.dim(),
            r.dim()
        );
        Ok(Self {
            input: LinearLayer::new_f32(w, Some(b)),
            recurrent: r.iter().copied().collect(),
            bias: rb.to_vec(),
            inputs,
            hidden,
        })
    }

    /// Runs over the frames in the order `frames` gives, writing each state
    /// into that row of `out` from column `at`. Each row of `gates` holds the
    /// frame's product with `input`, also from `3 · at`. `h` is the state
    /// before, and ends as it was after `keep` frames.
    fn forward(
        &self,
        h: &mut Vec<f32>,
        gates: ArrayView2<f32>,
        frames: impl Iterator<Item = usize>,
        keep: usize,
        out: &mut Array2<f32>,
        at: usize,
    ) {
        let n = self.hidden;
        let mut now = if h.is_empty() {
            vec![0.0; n]
        } else {
            h.clone()
        };
        let mut rec = vec![0.0f32; 3 * n];
        for (done, t) in frames.enumerate() {
            for ((r, w), b) in rec
                .iter_mut()
                .zip(self.recurrent.chunks_exact(n))
                .zip(&self.bias)
            {
                *r = dot(w, &now) + b;
            }
            let gate = gates.row(t);
            let gate = &gate.to_slice().expect("standard layout")[3 * at..][..3 * n];
            for i in 0..n {
                let reset = sigmoid(gate[i] + rec[i]);
                let update = sigmoid(gate[n + i] + rec[n + i]);
                let new = (gate[2 * n + i] + reset * rec[2 * n + i]).tanh();
                now[i] = (1.0 - update) * new + update * now[i];
            }
            out.slice_mut(s![t, at..at + n])
                .as_slice_mut()
                .expect("standard layout")
                .copy_from_slice(&now);
            if done + 1 == keep {
                h.clone_from(&now);
            }
        }
    }
}

/// The forward direction's memory; empty before the first frame.
pub type GruState = Vec<f32>;

/// One layer of a bidirectional `torch.nn.GRU`.
pub struct BiGru {
    forward: Gru,
    backward: Gru,
}

impl BiGru {
    pub fn load(weights: &ModelWeights, name: &str, layer: usize) -> Result<Self> {
        let forward = Gru::load(weights, name, &format!("l{layer}"))?;
        let backward = Gru::load(weights, name, &format!("l{layer}_reverse"))?;
        ensure!(
            (forward.inputs, forward.hidden) == (backward.inputs, backward.hidden),
            "{name}'s two directions differ in size"
        );
        Ok(Self { forward, backward })
    }

    pub fn inputs(&self) -> usize {
        self.forward.inputs
    }

    /// Values in one direction; [`forward`](Self::forward) gives twice as many.
    pub fn hidden(&self) -> usize {
        self.forward.hidden
    }

    /// What both directions take from their input, `[frames, inputs]` to
    /// `[frames, 6 · hidden]`: the part that does not depend on their memory.
    pub fn project(&self, x: ArrayView2<f32>) -> Array2<f32> {
        let (forward, backward) = (
            self.forward.input.matmul(&x),
            self.backward.input.matmul(&x),
        );
        let mut both = Array2::zeros((x.nrows(), 6 * self.hidden()));
        both.slice_mut(s![.., ..3 * self.hidden()]).assign(&forward);
        both.slice_mut(s![.., 3 * self.hidden()..])
            .assign(&backward);
        both
    }

    /// Projected frames to `[frames, 2 · hidden]`. The forward direction
    /// continues from `state`, left as it was after `keep` frames; the
    /// backward one starts from nothing at the last frame.
    pub fn forward(
        &self,
        state: &mut GruState,
        projected: ArrayView2<f32>,
        keep: usize,
    ) -> Array2<f32> {
        let (t, n) = (projected.nrows(), self.hidden());
        let mut out = Array2::zeros((t, 2 * n));
        self.forward
            .forward(state, projected, 0..t, keep, &mut out, 0);
        self.backward
            .forward(&mut Vec::new(), projected, (0..t).rev(), t, &mut out, n);
        out
    }
}

/// Four pairs of convolutions, each pair halving the frequencies, a linear
/// layer and the first GRU's projection: together the tower's features, which
/// need computing once per frame. Then its GRUs and output.
pub struct Tower {
    convs: Vec<Conv>,
    linear: LinearLayer,
    grus: Vec<BiGru>,
    out: LinearLayer,
    keys: usize,
    mels: usize,
}

/// The last two frames each convolution read.
#[derive(Default)]
pub struct TowerState(Vec<Vec<f32>>);

impl Tower {
    pub fn load(weights: &ModelWeights, name: &str, mels: usize) -> Result<Self> {
        let mut convs: Vec<Conv> = Vec::with_capacity(super::CONV_AHEAD);
        for block in 1..=super::CONV_AHEAD / 2 {
            for i in 1..=2 {
                let conv = Conv::load(weights, &format!("{name}.conv_block{block}"), i)?;
                let before = convs.last().map_or(1, |c| c.outputs);
                ensure!(
                    conv.inputs == before,
                    "{name}.conv_block{block}.conv{i} reads {} channels, but {before} come in",
                    conv.inputs
                );
                convs.push(conv);
            }
        }
        let channels = convs.last().map_or(0, |c| c.outputs);
        let freqs = mels >> (convs.len() / 2);
        let w = weights.get_array2(&format!("{name}.fc5.weight"))?;
        ensure!(
            freqs > 0 && w.ncols() == channels * freqs,
            "{name}.fc5.weight is {:?}, expected {channels} channels of {freqs} columns",
            w.dim()
        );
        let width = w.nrows();
        let (scale, shift) = norm(weights, &format!("{name}.bn5"), width, EPS_1D)?;
        // PyTorch flattens channels first; frames here are frequencies first.
        let w = Array2::from_shape_fn(w.dim(), |(o, j)| {
            w[[o, j % channels * freqs + j / channels]] * scale[o]
        });
        let gru = format!("{name}.gru");
        let mut grus = vec![BiGru::load(weights, &gru, 0)?];
        while weights.contains(&format!("{gru}.weight_ih_l{}", grus.len())) {
            grus.push(BiGru::load(weights, &gru, grus.len())?);
        }
        let mut inputs = width;
        for g in &grus {
            ensure!(
                g.inputs() == inputs,
                "{gru} reads {}, not {inputs}",
                g.inputs()
            );
            inputs = 2 * g.hidden();
        }
        let shape = weights.get_array2(&format!("{name}.fc.weight"))?.dim();
        ensure!(
            shape.1 == inputs,
            "{name}.fc.weight is {shape:?}, not {inputs} wide"
        );
        Ok(Self {
            convs,
            linear: LinearLayer::new_f32(w, Some(Array1::from(shift))),
            grus,
            out: linear(weights, &format!("{name}.fc"))?,
            keys: shape.0,
            mels,
        })
    }

    pub fn keys(&self) -> usize {
        self.keys
    }

    /// Values per frame of [`features`](Self::features).
    pub fn width(&self) -> usize {
        6 * self.grus[0].hidden()
    }

    /// The features of every frame whose surroundings are now known, given
    /// new frames of log-mel; `last` says no more will come.
    pub fn features(&self, state: &mut TowerState, mel: &[f32], last: bool) -> Vec<f32> {
        state.0.resize_with(self.convs.len(), Vec::new);
        let mut freqs = self.mels;
        let mut x = mel.to_vec();
        for (i, (conv, before)) in self.convs.iter().zip(&mut state.0).enumerate() {
            x = conv.forward(before, &x, freqs, last);
            if i % 2 == 1 {
                x = halve(&x, freqs, conv.outputs);
                freqs /= 2;
            }
        }
        let row = freqs * self.convs.last().map_or(1, |c| c.outputs);
        if x.is_empty() {
            return x;
        }
        let x = ArrayView2::from_shape((x.len() / row, row), &x).expect("whole frames");
        let mut y = self.linear.matmul(&x);
        y.mapv_inplace(|v| v.max(0.0));
        self.grus[0].project(y.view()).into_raw_vec_and_offset().0
    }

    /// The tower's value for each key, from its features.
    pub fn head(&self, state: &mut Vec<GruState>, x: ArrayView2<f32>, keep: usize) -> Array2<f32> {
        state.resize_with(self.grus.len(), Vec::new);
        let mut x = self.grus[0].forward(&mut state[0], x, keep);
        for (gru, h) in self.grus.iter().zip(state).skip(1) {
            x = gru.forward(h, gru.project(x.view()).view(), keep);
        }
        let mut y = self.out.matmul(&x.view());
        y.mapv_inplace(sigmoid);
        y
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}
