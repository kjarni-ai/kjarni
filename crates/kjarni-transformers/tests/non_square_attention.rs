use anyhow::Result;
use kjarni_transformers::{
    cpu::{
        encoder::encoder_self_attention::EncoderSelfAttention,
        encoder_decoder::decoder_cross_attn::DecoderCrossAttention,
    },
    encoder_decoder::decoder_self_attn::DecoderSelfAttention,
    linear_layer::LinearLayer,
};
use ndarray::{Array2, Array3};

const MODEL: usize = 48;
const HEADS: usize = 4;
const HEAD: usize = 8;
const INNER: usize = HEADS * HEAD;

fn projection(out: usize, input: usize) -> LinearLayer {
    let weight = Array2::from_shape_fn((out, input), |(i, j)| if i == j { 1.0 } else { 0.0 });
    LinearLayer::new_f32(weight, None)
}

fn states(len: usize, offset: usize) -> Array3<f32> {
    Array3::from_shape_fn((1, len, MODEL), |(_, pos, col)| {
        ((pos * (col + 1) + col * 3 + offset) % 19) as f32 / 19.0
    })
}

// Rectangular identity projections keep the first INNER channels for Q/K/V and
// zero-pad the output. Compute unscaled T5 attention directly per head.
fn reference(q: &Array3<f32>, kv: &Array3<f32>, causal: bool) -> Array3<f32> {
    let mut expected = Array3::zeros(q.raw_dim());
    for pos in 0..q.dim().1 {
        let end = if causal { pos + 1 } else { kv.dim().1 };
        for h in 0..HEADS {
            let channels = h * HEAD..(h + 1) * HEAD;
            let weights: Vec<f32> = (0..end)
                .map(|k| {
                    channels
                        .clone()
                        .map(|d| q[[0, pos, d]] * kv[[0, k, d]])
                        .sum::<f32>()
                        .exp()
                })
                .collect();
            let total: f32 = weights.iter().sum();
            for d in channels {
                expected[[0, pos, d]] = (0..end).map(|k| weights[k] * kv[[0, k, d]] / total).sum();
            }
        }
    }
    expected
}

fn check(actual: Array3<f32>, expected: Array3<f32>) {
    assert_eq!(actual.dim(), expected.dim());
    for (index, value) in actual.indexed_iter() {
        assert!(
            (value - expected[index]).abs() < 1e-5,
            "{index:?}: {value} != {}",
            expected[index]
        );
    }
}

#[test]
fn non_square_encoder_self_attention() -> Result<()> {
    let x = states(3, 0);
    let attention = EncoderSelfAttention::new(
        INNER,
        HEADS,
        projection(INNER, MODEL),
        projection(INNER, MODEL),
        projection(INNER, MODEL),
        projection(MODEL, INNER),
    )
    .with_no_qk_scaling();
    check(
        attention.forward(&x, &Array2::ones((1, 3)), None, None)?,
        reference(&x, &x, false),
    );
    Ok(())
}

#[test]
fn non_square_decoder_self_attention() -> Result<()> {
    let x = states(3, 0);
    let attention = DecoderSelfAttention::new(
        INNER,
        HEADS,
        projection(INNER, MODEL),
        projection(INNER, MODEL),
        projection(INNER, MODEL),
        projection(MODEL, INNER),
    )
    .with_no_qk_scaling();
    let (output, k, v) = attention.forward(&x, None, None, None)?;
    assert_eq!(k.dim(), (1, 3, INNER));
    assert_eq!(v.dim(), (1, 3, INNER));
    check(output, reference(&x, &x, true));
    Ok(())
}

#[test]
fn non_square_decoder_cross_attention() -> Result<()> {
    let q = states(2, 5);
    let kv = states(3, 0);
    let attention = DecoderCrossAttention::new(
        INNER,
        HEADS,
        projection(INNER, MODEL),
        projection(INNER, MODEL),
        projection(INNER, MODEL),
        projection(MODEL, INNER),
    )
    .with_no_qk_scaling();
    let (k, v) = attention.precompute_encoder_kv(&kv)?;
    check(
        attention.forward(&q, &k, &v, None)?,
        reference(&q, &kv, false),
    );
    Ok(())
}
