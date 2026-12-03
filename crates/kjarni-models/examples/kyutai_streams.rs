//! How many live Kyutai streams one machine keeps up with: N streams on one
//! model, each fed 80 ms of audio per call, as a live source delivers it.
//! A batch is real time while one call takes under 80 ms. Each stream first
//! hears a minute of audio, so the language model attends over its whole
//! window, as it does for any stream past its first minute.
//!
//! ```text
//! cargo run --release -p kjarni-models --example kyutai_streams -- gpu 1 4 16 32
//! cargo run --release -p kjarni-models --example kyutai_streams -- cpu 1 2 4
//! ```
//!
//! Downloads `kyutai-stt-1b-en-fr` (2.4 GB) on first use. Every stream reads
//! the repository's Kennedy clip, from a different starting point.

use std::time::Instant;

use kjarni_models::models::kyutai_stt::{KyutaiModel, KyutaiOptions, KyutaiStream};
use kjarni_transformers::WgpuContext;
use kjarni_transformers::audio::{AudioLoaderConfig, load_audio};
use kjarni_transformers::models::registry::{ModelType, get_default_cache_dir};
use kjarni_transformers::tensor::DType;

/// One frame of audio at 24 kHz.
const FRAME: usize = 1920;
/// Calls timed per batch size.
const CALLS: usize = 50;
/// Calls before timing: the language model's window of 750 frames, full.
const WARM_UP: usize = 760;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let gpu = args.first().map(String::as_str) == Some("gpu");
    let sizes: Vec<usize> = args[1..]
        .iter()
        .map(|a| a.parse())
        .collect::<Result<_, _>>()?;
    anyhow::ensure!(
        !sizes.is_empty(),
        "usage: kyutai_streams <cpu|gpu> <streams>..."
    );
    let largest = *sizes.iter().max().unwrap();

    let model_type = ModelType::KyutaiStt1bEnFr;
    kjarni_models::models::kyutai_stt::KyutaiStt::from_registry(
        model_type,
        None,
        &KyutaiOptions::default(),
        true,
    )
    .await?; // downloads
    let options = if gpu {
        KyutaiOptions {
            gpu: Some(WgpuContext::new().await?),
            max_streams: largest,
            ..Default::default()
        }
    } else {
        KyutaiOptions {
            lm_dtype: Some(DType::Q8_0),
            ..Default::default()
        }
    };
    let model =
        KyutaiModel::from_folder_with(&model_type.cache_dir(&get_default_cache_dir()), &options)?;
    let clip = load_audio(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../kjarni/tests/fixtures/speech.wav"),
        &AudioLoaderConfig {
            target_sample_rate: 24_000,
            mono: true,
            normalize: false,
            max_duration_secs: None,
            target_duration_secs: None,
        },
    )?
    .samples;

    println!("device  streams  ms per 80 ms call  real time  stream-seconds per second");
    for &n in &sizes {
        let mut streams: Vec<KyutaiStream> =
            (0..n).map(|_| model.stream()).collect::<Result<_, _>>()?;
        let mut times = Vec::with_capacity(CALLS);
        for call in 0..WARM_UP + CALLS {
            let mut items: Vec<(&mut KyutaiStream, &[f32])> = streams
                .iter_mut()
                .enumerate()
                .map(|(i, s)| {
                    let at = ((call + i * 7) * FRAME) % (clip.len() - FRAME);
                    (s, &clip[at..at + FRAME])
                })
                .collect();
            let start = Instant::now();
            model.push_batch(&mut items)?;
            if call >= WARM_UP {
                times.push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = times[times.len() / 2];
        println!(
            "{:6}  {n:7}  {median:17.1}  {:>9}  {:25.1}",
            if gpu { "gpu" } else { "cpu" },
            if median < 80.0 { "yes" } else { "no" },
            n as f64 * 80.0 / median
        );
    }
    Ok(())
}
