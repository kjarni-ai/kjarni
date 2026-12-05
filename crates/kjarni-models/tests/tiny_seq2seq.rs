//! BART, Marian and T5 against transformers 4.57, on the tiny random
//! checkpoints in `tests/tiny`, written by `seq2seq.py` there.
//!
//! For each input: the decoder's logits at every position, teacher-forced on
//! the greedy output; greedy decoding; and beam search with two settings,
//! which cover no_repeat_ngram_size, min_length, length_penalty and early
//! stopping. Each runs on the CPU here, and BART and Marian on the GPU in the
//! `#[ignore]`d tests (CI runs them on lavapipe).

use std::path::{Path, PathBuf};

use kjarni_models::models::bart::model::BartModel;
use kjarni_models::models::t5::model::T5Model;
use kjarni_transformers::WgpuContext;
use kjarni_transformers::common::{
    BeamSearchParams, DecodingStrategy, GenerationConfig, HFGenerationConfig,
};
use kjarni_transformers::encoder_decoder::traits::EncoderDecoderGenerationBackend;
use kjarni_transformers::encoder_decoder::{
    CpuBackend, EncoderDecoderLanguageModel, run_beam_search,
};
use kjarni_transformers::gpu::encoder_decoder::backend::GpuEncoderDecoderBackend;
use kjarni_transformers::models::base::ModelLoadConfig;
use kjarni_transformers::pipeline::{EncoderDecoderModelFactory, Seq2SeqLoader};
use kjarni_transformers::tensor::DType;
use kjarni_transformers::traits::Device;
use ndarray::s;
use serde_json::Value;

const TOL: f32 = 1e-4;

fn dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/tiny")
        .join(name)
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

async fn load<M: EncoderDecoderModelFactory>(name: &str, gpu: bool) -> M {
    let ctx = if gpu {
        Some(WgpuContext::new().await.unwrap())
    } else {
        None
    };
    let device = if gpu { Device::Wgpu } else { Device::Cpu };
    let config = ModelLoadConfig {
        target_dtype: Some(DType::F32),
        ..Default::default()
    };
    Seq2SeqLoader::load_from_pretrained(
        &dir(name),
        device,
        ctx,
        Some(config),
        HFGenerationConfig::load_or_default(&dir(name)),
    )
    .unwrap_or_else(|e| panic!("{name}: {e:#}"))
}

fn generation(
    max_length: usize,
    strategy: DecodingStrategy,
    min: usize,
    ngram: usize,
) -> GenerationConfig {
    GenerationConfig {
        max_length,
        min_length: min,
        no_repeat_ngram_size: ngram,
        repetition_penalty: 1.0,
        max_new_tokens: None,
        add_bos_token: false,
        strategy,
        ..Default::default()
    }
}

/// The largest difference from transformers seen, and where.
#[derive(Default)]
struct Worst {
    diff: f32,
    at: (usize, usize),
    values: (f32, f32),
}

impl Worst {
    fn see(&mut self, got: f32, want: &Value, pos: usize, i: usize) {
        let want = want.as_f64().unwrap() as f32;
        let diff = (got - want).abs();
        if diff > self.diff || diff.is_nan() {
            *self = Self {
                diff,
                at: (pos, i),
                values: (got, want),
            };
        }
    }

    fn check(&self, what: &str) {
        let ((pos, i), (got, want)) = (self.at, self.values);
        eprintln!("{what}: largest difference {:.2e}", self.diff);
        assert!(
            self.diff < TOL,
            "{what}: position {pos}, logit {i}: {got} vs {want}"
        );
    }
}

/// Teacher-forced logits, greedy and beam search, on one backend. The GPU
/// decoder takes one new token per step, as generation feeds it, so only the
/// CPU also runs every position in one pass (`all_at_once`).
async fn check<B: EncoderDecoderGenerationBackend>(
    name: &str,
    model: &dyn EncoderDecoderLanguageModel,
    backend: &B,
    all_at_once: bool,
) {
    let text = std::fs::read_to_string(dir(name).join("expected.json")).unwrap();
    let e: Value = serde_json::from_str(&text).unwrap();
    let max_length = e["max_length"].as_u64().unwrap() as usize;

    for (n, case) in e["inputs"].as_array().unwrap().iter().enumerate() {
        let input = case["text"].as_str().unwrap();
        let ids = u32s(&case["ids"]);
        assert_eq!(
            model.encode_input(input).unwrap(),
            ids,
            "{name} input {n}: ids"
        );

        let dec = u32s(&case["decoder_ids"]);
        if all_at_once {
            let state = backend.encode(model, &ids, 1).await.unwrap();
            let tokens = backend.create_token_tensor(&dec, 1).unwrap();
            let mut cache = model.new_cache(1, max_length, 1).unwrap();
            let logits = backend
                .decode_step(model, &tokens, &state, cache.as_mut())
                .await
                .unwrap();
            let mut worst = Worst::default();
            for (pos, row) in case["logits"].as_array().unwrap().iter().enumerate() {
                for (i, w) in row.as_array().unwrap().iter().enumerate() {
                    worst.see(logits[[0, pos, i]], w, pos, i);
                }
            }
            worst.check(&format!("{name} input {n}, all positions at once"));
        }

        // The same logits one token at a time through the cache, as generation runs.
        let state = backend.encode(model, &ids, 1).await.unwrap();
        let mut cache = model.new_cache(1, max_length, 1).unwrap();
        let mut tokens = backend.create_token_tensor(&dec[..1], 1).unwrap();
        let mut worst = Worst::default();
        for pos in 0..dec.len() {
            if pos > 0 {
                backend
                    .update_token_tensor(&mut tokens, &dec[pos..pos + 1])
                    .unwrap();
            }
            let step = backend
                .decode_step(model, &tokens, &state, cache.as_mut())
                .await
                .unwrap();
            // What generation does with the logits before searching: the GPU
            // head leaves `final_logits_bias` to this, and Marian bans the pad.
            let mut got = step.slice(s![0, -1, ..]).to_owned();
            model.adjust_logits(&mut got.view_mut());
            let row = &case["logits"][pos];
            for (i, w) in row.as_array().unwrap().iter().enumerate() {
                if got[i] != f32::NEG_INFINITY {
                    worst.see(got[i], w, pos, i);
                }
            }
            cache.increment_len(1);
        }
        worst.check(&format!("{name} input {n}, one token at a time"));

        let greedy = generation(max_length, DecodingStrategy::Greedy, 0, 0);
        let got = run_beam_search(model, backend, input, &greedy)
            .await
            .unwrap();
        assert_eq!(
            got.trim(),
            case["greedy"].as_str().unwrap(),
            "{name} input {n}: greedy"
        );

        for beam in case["beam"].as_array().unwrap() {
            let p = &beam["params"];
            let config = generation(
                max_length,
                DecodingStrategy::BeamSearch(BeamSearchParams {
                    num_beams: p["num_beams"].as_u64().unwrap() as usize,
                    length_penalty: p["length_penalty"].as_f64().unwrap() as f32,
                    early_stopping: p["early_stopping"].as_bool().unwrap(),
                }),
                p["min_length"].as_u64().unwrap() as usize,
                p["no_repeat_ngram_size"].as_u64().unwrap() as usize,
            );
            let got = run_beam_search(model, backend, input, &config)
                .await
                .unwrap();
            assert_eq!(
                got.trim(),
                beam["text"].as_str().unwrap(),
                "{name} input {n}: beam search {p}"
            );
        }
    }
}

async fn run<M: EncoderDecoderModelFactory + EncoderDecoderLanguageModel>(name: &str, gpu: bool) {
    let model: M = load(name, gpu).await;
    if gpu {
        let backend = GpuEncoderDecoderBackend::new(model.context().unwrap()).unwrap();
        check(name, &model, &backend, false).await;
    } else {
        check(name, &model, &CpuBackend, true).await;
    }
}

macro_rules! tiny_tests {
    ($($cpu:ident, $gpu:ident => $model:ty, $name:expr;)*) => {$(
        #[tokio::test]
        async fn $cpu() {
            run::<$model>($name, false).await;
        }

        #[tokio::test]
        #[ignore = "GPU required"]
        async fn $gpu() {
            run::<$model>($name, true).await;
        }
    )*};
}

tiny_tests! {
    tiny_bart, tiny_bart_on_the_gpu => BartModel, "bart";
    tiny_marian, tiny_marian_on_the_gpu => BartModel, "marian";
}

/// T5 runs on the CPU only; loading it on the GPU is refused.
#[tokio::test]
async fn tiny_t5() {
    run::<T5Model>("t5", false).await;
}
