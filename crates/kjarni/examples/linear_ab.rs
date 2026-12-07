//! A/B timings across model kinds, for comparing two builds of the CPU kernels.
//! Prints one line per scenario: median milliseconds, then the output, so the two
//! builds can be checked to have done the same work.
//!
//! cargo run --release -p kjarni --example linear_ab -- <scenario>
use kjarni::classifier::Classifier;
use kjarni::embedder::Embedder;
use kjarni::generator::Generator;
use kjarni::summarizer::Summarizer;
use kjarni::transcriber::Transcriber;
use kjarni::translator::Translator;
use std::time::Instant;

const RUNS: usize = 7;

fn words(n: usize) -> String {
    let base = "The river town keeps its old stone bridge, a market on Saturdays, a small museum about \
                the railway, and a harbour where fishing boats still land their catch every morning. ";
    base.split_whitespace()
        .cycle()
        .take(n)
        .collect::<Vec<_>>()
        .join(" ")
}

fn median(mut t: Vec<f64>) -> f64 {
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

async fn time<F, Fut, T>(mut f: F) -> (f64, T)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = T>,
{
    let mut out = f().await;
    let mut t = Vec::new();
    for _ in 0..RUNS {
        let s = Instant::now();
        out = f().await;
        t.push(s.elapsed().as_secs_f64() * 1e3);
    }
    (median(t), out)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let arg = std::env::args().nth(1).expect("scenario");
    let parts: Vec<&str> = arg.split(':').collect();
    let (ms, out): (f64, String) = match parts[..] {
        // gen:<model>:<prompt words>:<new tokens>[:gguf]
        ["gen", model, n, new, ..] => {
            let gguf = parts.get(4) == Some(&"gguf");
            let g = Generator::builder(model)
                .greedy()
                .max_tokens(new.parse()?)
                .with_load_config(|b| b.prefer_gguf(gguf))
                .build()
                .await?;
            let prompt = format!(
                "{}\nSummarise the text above in one sentence:",
                words(n.parse()?)
            );
            let (ms, r) = time(|| g.generate(&prompt)).await;
            (ms, r?)
        }
        // cached:<model>: a long shared prefix, then a new question each turn
        ["cached", model] => {
            let g = Generator::builder(model)
                .greedy()
                .max_tokens(8)
                .prefix_cache(true)
                .build()
                .await?;
            let doc = words(380);
            g.generate(&format!("{doc}\nQ: What is in the museum?\nA:"))
                .await?;
            let mut i = 0;
            let (ms, r) = time(|| {
                i += 1;
                let p = format!(
                    "{doc}\nQ: Name one thing the town keeps, answer number {i}, briefly.\nA:"
                );
                let g = &g;
                async move { g.generate(&p).await }
            })
            .await;
            (ms, r?)
        }
        // classify:<model>:<batch>[:bf16]
        ["classify", model, batch, ..] => {
            let mut b = Classifier::builder(model).quiet(true);
            if parts.get(3) == Some(&"bf16") {
                b = b.bf16();
            }
            let c = b.build().await?;
            let texts: Vec<String> = (0..batch.parse()?)
                .map(|i| format!("Review {i}: {}", words(12 + i % 20)))
                .collect();
            let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
            let (ms, r) = time(|| c.classify_batch(&refs)).await;
            (
                ms,
                format!(
                    "{:?}",
                    r?.iter().map(|x| x.label.clone()).collect::<Vec<_>>()
                ),
            )
        }
        // embed:<model>:<batch>[:bf16]
        ["embed", model, batch, ..] => {
            let bf16 = parts.get(3) == Some(&"bf16");
            let e = Embedder::builder(model)
                .quiet(true)
                .with_load_config(|b| if bf16 { b.bf16() } else { b })
                .build()
                .await?;
            let texts: Vec<String> = (0..batch.parse()?).map(|i| words(8 + i % 30)).collect();
            let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
            let (ms, r) = time(|| e.embed_batch(&refs)).await;
            let v = r?;
            (ms, format!("{:.6} {:.6}", v[0][0], v[v.len() - 1][5]))
        }
        // translate:<model>:<src>:<dst>:<beams>[:bf16]
        ["translate", model, src, dst, beams, ..] => {
            let bf16 = parts.get(5) == Some(&"bf16");
            let t = Translator::builder(model)
                .num_beams(beams.parse()?)
                .with_load_config(|b| if bf16 { b.bf16() } else { b })
                .build()
                .await?;
            let text = "The meeting is moved to Thursday at ten. Please bring the signed contract and \
                        the notes from last week, and tell the others that lunch is included.";
            let (ms, r) = time(|| t.translate(text, src, dst)).await;
            (ms, r?)
        }
        // summarize:<model>[:bf16]
        ["summarize", model, ..] => {
            let bf16 = parts.get(2) == Some(&"bf16");
            let s = Summarizer::builder(model)
                .with_load_config(|b| if bf16 { b.bf16() } else { b })
                .build()
                .await?;
            let text = words(300);
            let (ms, r) = time(|| s.summarize(&text)).await;
            (ms, r?)
        }
        // transcribe:<model>:<file>
        ["transcribe", model, file] => {
            let t = Transcriber::builder(model).quiet().build().await?;
            let (ms, r) = time(|| async { t.transcribe_file(file) }).await;
            (ms, r?.text)
        }
        _ => anyhow::bail!("unknown scenario {arg}"),
    };
    println!("{ms:.1}\t{}", out.trim().replace('\n', " "));
    Ok(())
}
