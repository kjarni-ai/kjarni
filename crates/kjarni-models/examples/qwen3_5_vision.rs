//! Asks Qwen 3.5 about an image, on the CPU, greedily.
//!
//! cargo run --release -p kjarni-models --features image-io --example qwen3_5_vision -- \
//!     <model dir> <image.jpg|png> "What is in this image?"
//!
//! The model directory is a Hugging Face snapshot of a Qwen 3.5 checkpoint
//! with its vision tower, such as Qwen/Qwen3.5-0.8B:
//! `hf download Qwen/Qwen3.5-0.8B` and the path it prints.
use std::path::PathBuf;

use anyhow::{Context, Result};
use kjarni_models::models::clip::decode_image_file;
use kjarni_models::models::qwen3_5::{
    ImageProcessorConfig, Qwen3_5Model, Qwen3_5Vision, vision::image_placeholder,
};
use kjarni_transformers::{Device, models::LanguageModel, weights::ModelWeights};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(
        args.get(1)
            .context("usage: <model dir> <image> [question]")?,
    );
    let image = PathBuf::from(
        args.get(2)
            .context("usage: <model dir> <image> [question]")?,
    );
    let question = args
        .get(3)
        .map_or("Describe this image in one sentence.", String::as_str);

    let model = Qwen3_5Model::from_pretrained(&dir, Device::Cpu, None, None, None)?;
    let vision = Qwen3_5Vision::load(&ModelWeights::new(&dir)?)?;
    let mut processor = ImageProcessorConfig::from_json(
        &std::fs::read_to_string(dir.join("preprocessor_config.json"))
            .context("reading preprocessor_config.json")?,
    )?;
    // The checkpoint allows 16.7M pixels, 65,536 patches; about a megapixel,
    // 4,096 patches and 1,024 tokens, is plenty for a question about a photo.
    processor.size.longest_edge = processor.size.longest_edge.min(1 << 20);
    let rgb = decode_image_file(&image)?;
    let patches = processor.preprocess_rgb8(&rgb.pixels, rgb.width, rgb.height)?;

    let prompt = format!(
        "<|im_start|>user\n{}{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        image_placeholder(patches.tokens(vision.config.spatial_merge_size))
    );
    let ids = model
        .tokenizer()
        .encode(prompt.as_str(), false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec();

    let max_new = 128;
    let mut cache = model.new_cache(1, ids.len() + max_new, 1)?;
    let mut logits = model.forward_with_images(&vision, &ids, &[patches], cache.as_mut())?;
    let mut out = Vec::new();
    let end = model.tokenizer().token_to_id("<|im_end|>");
    for _ in 0..max_new {
        let last = logits.row(logits.nrows() - 1);
        let next = last
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        if Some(next) == end || model.config().eos_token_id.contains(&next) {
            break;
        }
        out.push(next);
        logits = model.forward_with_images(&vision, &[next], &[], cache.as_mut())?;
    }
    println!(
        "{}",
        model
            .tokenizer()
            .decode(&out, true)
            .map_err(anyhow::Error::msg)?
    );
    Ok(())
}
