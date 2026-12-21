//! A loaded model holds about one copy of its weights.
//!
//! Three separate duplications once held Whisper-small at 1.9 times its weight
//! file and distilbart at 1.85: the global mmap cache kept every weight file
//! resident for the life of the process, `StdFeedForward` stored its matrices
//! twice, and the encoder, the decoder and the pipeline each loaded the token
//! embedding table on their own. None of that is visible in any output, only in
//! memory, so this checks the memory directly.
//!
//! One test in its own file, so it has the process to itself: cargo runs the
//! tests within a file in parallel, and another test's allocations would land in
//! the same counters. Linux only, since it reads `/proc/self/status`.

#![cfg(target_os = "linux")]

use std::path::Path;

/// Resident memory of the process in bytes: heap plus mapped files.
fn rss_bytes() -> u64 {
    status_bytes("VmRSS:")
}

/// The highest resident memory the process has reached.
fn peak_bytes() -> u64 {
    status_bytes("VmHWM:")
}

fn status_bytes(key: &str) -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let kb: u64 = status
        .lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
        .expect("VmRSS in /proc/self/status");
    kb * 1024
}

fn file_bytes(dir: &Path) -> u64 {
    std::fs::metadata(dir.join("model.safetensors"))
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .len()
}

/// Within this of the weight file: room for buffers, the tokenizer and
/// allocator overhead, well short of the second copy the bugs above added.
const MAX_RATIO: f64 = 1.3;

/// Peak while loading. The file is read as the weights are copied out, and each
/// tensor's pages are released once copied, so the peak stays near one copy; it
/// was twice the file when the whole mapping stayed resident during the load.
const MAX_PEAK_RATIO: f64 = 1.5;

/// The two tests read process-wide counters, so they take turns.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A word-embedding table of this many bytes is written to a safetensors file.
/// Same shape class as bge-m3's (250k x 1024 f32, 1 GB), smaller to keep the
/// test quick.
const TABLE_ROWS: usize = 120_000;
const TABLE_COLS: usize = 1024;

/// Write `emb.weight` ([rows, cols] f32) as a minimal safetensors file plus the
/// config.json `ModelWeights::new` expects, without holding the table in memory.
fn write_table_model(dir: &Path) -> u64 {
    use std::io::Write;
    let bytes = (TABLE_ROWS * TABLE_COLS * 4) as u64;
    let header = format!(
        r#"{{"emb.weight":{{"dtype":"F32","shape":[{TABLE_ROWS},{TABLE_COLS}],"data_offsets":[0,{bytes}]}}}}"#
    );
    std::fs::write(
        dir.join("config.json"),
        r#"{ "hidden_size": 1024, "vocab_size": 120000 }"#,
    )
    .unwrap();
    let mut f =
        std::io::BufWriter::new(std::fs::File::create(dir.join("model.safetensors")).unwrap());
    f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    let row: Vec<u8> = (0..TABLE_COLS)
        .flat_map(|i| (i as f32 * 0.5).to_le_bytes())
        .collect();
    for _ in 0..TABLE_ROWS {
        f.write_all(&row).unwrap();
    }
    f.flush().unwrap();
    bytes
}

/// An f32 word-embedding table stays in the mapped weight file instead of being
/// copied: loading it must not make the table resident. bge-m3's table is about
/// 1 GB of its 2.2 GB, and a copy of it showed up as a ~1 GB higher peak.
#[test]
fn f32_embedding_table_is_not_copied() {
    let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::TempDir::new().unwrap();
    let table = write_table_model(dir.path());
    let weights = kjarni_transformers::weights::ModelWeights::new(dir.path()).expect("open");

    let (before, peak_before) = (rss_bytes(), peak_bytes());
    let emb = kjarni_transformers::cpu::embeddings::Embeddings::from_weights(
        &weights,
        "emb.weight",
        None,
        None,
        None,
    )
    .expect("load embeddings");
    let grown = rss_bytes().saturating_sub(before);
    let peak = peak_bytes().saturating_sub(peak_before.max(before));
    eprintln!(
        "embedding table {:.0} MB: resident +{:.0} MB, peak +{:.0} MB",
        table as f64 / 1e6,
        grown as f64 / 1e6,
        peak as f64 / 1e6
    );
    // A copy would add the whole table; mapping adds pages only as touched.
    assert!(
        (grown as f64) < table as f64 * 0.1,
        "loading copied the table: +{grown} bytes resident for a {table} byte table"
    );
    assert!(
        (peak as f64) < table as f64 * 0.1,
        "loading peaked at +{peak} bytes for a {table} byte table"
    );
    drop(emb);
}

#[test]
#[ignore = "downloads whisper-small and distilbart-cnn"]
fn models_hold_one_copy_of_their_weights() {
    // A plain test holding the lock around its own runtime: the lock is not
    // held across an await in the test harness's runtime.
    let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            for name in ["whisper-small", "distilbart-cnn"] {
                kjarni::registry::download_model(name, false, true)
                    .await
                    .unwrap();
            }
            let cache = kjarni_transformers::models::get_default_cache_dir();
            let whisper_dir = cache.join("openai_whisper-small");
            let bart_dir = cache.join("olafuraron_distilbart-cnn-12-6");
            let (whisper_file, bart_file) = (file_bytes(&whisper_dir), file_bytes(&bart_dir));

            let before = rss_bytes();
            let peak_before = peak_bytes();
            let transcriber = kjarni::transcriber::Transcriber::builder("whisper-small")
                .quiet()
                .build()
                .await
                .expect("load whisper-small");
            let whisper = rss_bytes() - before;
            let ratio = whisper as f64 / whisper_file as f64;
            eprintln!(
                "whisper-small: {:.0} MB for a {:.0} MB file ({ratio:.2}x)",
                whisper as f64 / 1e6,
                whisper_file as f64 / 1e6
            );
            assert!(
                ratio < MAX_RATIO,
                "whisper-small holds {ratio:.2}x its weight file"
            );
            // Only meaningful for the first model: the peak is a high-water mark.
            let peak = (peak_bytes() - peak_before.max(before)) as f64 / whisper_file as f64;
            eprintln!("whisper-small peak while loading: {peak:.2}x its file");
            assert!(
                peak < MAX_PEAK_RATIO,
                "whisper-small peaked at {peak:.2}x its weight file"
            );
            drop(transcriber);

            let before = rss_bytes();
            let summarizer = kjarni::Summarizer::builder("distilbart-cnn")
                .quiet()
                .build()
                .await
                .expect("load distilbart-cnn");
            let bart = rss_bytes().saturating_sub(before);
            let ratio = bart as f64 / bart_file as f64;
            eprintln!(
                "distilbart-cnn: {:.0} MB for a {:.0} MB file ({ratio:.2}x)",
                bart as f64 / 1e6,
                bart_file as f64 / 1e6
            );
            assert!(
                ratio < MAX_RATIO,
                "distilbart-cnn holds {ratio:.2}x its weight file"
            );
            drop(summarizer);
        });
}
