//! Times a GGUF model's prefill and decode on the CPU or the GPU, loading it
//! once: for a mixture of experts on the GPU, attention runs there and the
//! experts on the CPU.
//!
//! cargo run --release -p kjarni --example moe_bench -- qwen3.5-35b-a3b gpu 200 64
use kjarni::generator::Generator;
use std::time::Instant;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = args.get(1).map_or("qwen3.5-35b-a3b", String::as_str);
    let gpu = args.get(2).is_some_and(|d| d == "gpu");
    let words: usize = args.get(3).map_or(200, |n| n.parse().unwrap());
    let new: usize = args.get(4).map_or(64, |n| n.parse().unwrap());
    // PROMPT_FILE: the first `words` words of a text file, rather than a
    // repeated sentence, which routes unlike real text.
    let text = std::env::var("PROMPT_FILE")
        .map(|p| std::fs::read_to_string(p).expect("PROMPT_FILE"))
        .ok();
    let prompt = format!(
        "{}\nSummarise the text above in one sentence.",
        text.as_deref()
            .map(|t| t
                .split_whitespace()
                .cycle()
                .take(words)
                .collect::<Vec<_>>()
                .join(" "))
            .unwrap_or_else(|| (0..words)
                .map(|i| ["the", "river", "carried", "stones", "past", "old", "mills"][i % 7])
                .collect::<Vec<_>>()
                .join(" "))
    );
    // PROMPT: the whole prompt instead, such as one that keeps the model
    // writing so every requested token is decoded.
    let prompt = std::env::var("PROMPT").unwrap_or(prompt);
    // N_CPU_MOE: on the GPU, keep only the first N layers' experts on the CPU.
    let split: Option<usize> = std::env::var("N_CPU_MOE").ok().map(|n| n.parse().unwrap());
    let build = |n: usize| {
        let b = Generator::builder(model)
            .greedy()
            .max_tokens(n)
            .with_load_config(|c| {
                let c = c.prefer_gguf(true);
                match split {
                    Some(layers) => c.n_cpu_moe(layers),
                    None => c.cpu_moe(gpu),
                }
            });
        if gpu { b.gpu() } else { b }
    };
    let t = Instant::now();
    let one = build(1).build().await?;
    eprintln!("load {:.1} s", t.elapsed().as_secs_f64());
    one.generate(&prompt).await?;
    let t = Instant::now();
    one.generate(&prompt).await?;
    let first = t.elapsed().as_secs_f64();
    drop(one);
    let g = build(new).build().await?;
    g.generate(&prompt).await?;
    let t = Instant::now();
    let text = g.generate(&prompt).await?;
    let all = t.elapsed().as_secs_f64();
    println!(
        "{} {model}: first token {first:.2} s, then {:.1} tokens/s",
        if gpu { "gpu" } else { "cpu" },
        (new - 1) as f64 / (all - first)
    );
    println!(
        "{}",
        text.replace('\n', " ")
            .chars()
            .take(160)
            .collect::<String>()
    );
    Ok(())
}
