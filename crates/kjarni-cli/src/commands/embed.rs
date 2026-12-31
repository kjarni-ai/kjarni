//! Text embedding command with colored output.

use anyhow::{Result, anyhow};
use colored::*;
use kjarni::{PoolingStrategy, embedder::Embedder};

pub async fn run(
    input: Option<&str>,
    model: &str,
    model_path: Option<&str>,
    format: &str,
    normalize: bool,
    pooling: Option<&str>,
    gpu: bool,
    quiet: bool,
) -> Result<()> {
    // Fail on an unknown model here, with suggestions, rather than letting the
    // builder report it without context. A path is loaded as it is, whatever
    // `--model` says.
    if model_path.is_none() {
        let _ = crate::commands::util::resolve_model(model, Some("embedding"))?;
    }

    let text = crate::commands::util::resolve_input(input)?;

    let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
    let is_batch = lines.len() > 1;

    let embedder = embedder_builder(model, model_path, normalize, pooling, gpu)?
        .build()
        .await
        .map_err(|e| anyhow!("Failed to load embedder: {}", e))?;

    if is_batch {
        let embeddings = embedder
            .embed_batch(&lines)
            .await
            .map_err(|e| anyhow!("Embedding failed: {}", e))?;
        let output = format_batch(&lines, &embeddings, format, model, quiet)?;
        print!("{}", output);
    } else {
        let text_str = lines.first().copied().unwrap_or(&text);
        let embedding = embedder
            .embed(text_str)
            .await
            .map_err(|e| anyhow!("Embedding failed: {}", e))?;
        let output = format_single(text_str, &embedding, model, format, quiet)?;
        print!("{}", output);
    }

    Ok(())
}

/// The embedder `kjarni embed` runs. Pooling is set only when asked for, so
/// by default each model pools the way it was trained to.
fn embedder_builder(
    model: &str,
    model_path: Option<&str>,
    normalize: bool,
    pooling: Option<&str>,
    gpu: bool,
) -> Result<kjarni::embedder::EmbedderBuilder> {
    let mut builder = if let Some(path) = model_path {
        Embedder::from_path(path)
    } else {
        Embedder::builder(model)
    };
    builder = builder.normalize(normalize);
    if let Some(pooling) = pooling {
        let strategy: PoolingStrategy = pooling
            .parse()
            .map_err(|e: String| anyhow!("Invalid pooling strategy: {}", e))?;
        builder = builder.pooling(strategy);
    }
    if gpu {
        builder = builder.gpu();
    }
    Ok(builder)
}

fn format_single(
    text: &str,
    embedding: &[f32],
    model: &str,
    format: &str,
    quiet: bool,
) -> Result<String> {
    match format {
        "json" => {
            let output = serde_json::json!({
                "text": text,
                "embedding": embedding,
                "model": model,
                "dim": embedding.len()
            });
            Ok(format!("{}\n", serde_json::to_string_pretty(&output)?))
        }
        "jsonl" => Ok(format!("{}\n", serde_json::to_string(&embedding)?)),
        "raw" => Ok(format!(
            "{}\n",
            embedding
                .iter()
                .map(|f| f.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        )),
        "text" => {
            if quiet {
                Ok(format!("{}\n", embedding.len()))
            } else {
                let mut output = String::new();
                output.push_str(&format!(
                    "\n  {} \"{}\"\n",
                    "Embedded".dimmed(),
                    truncate(text, 50).white()
                ));
                output.push_str(&format!("  {} {}\n", "Model:".dimmed(), model.cyan()));
                output.push_str(&format!(
                    "  {} {} dimensions\n\n",
                    "Dim:".dimmed(),
                    format!("{}", embedding.len()).green()
                ));

                // Show first few values as a preview
                let preview: Vec<String> = embedding
                    .iter()
                    .take(8)
                    .map(|v| format!("{:>8.5}", v))
                    .collect();
                output.push_str(&format!(
                    "  {} [{}{}]\n",
                    "Vector:".dimmed(),
                    preview.join(", ").dimmed(),
                    if embedding.len() > 8 { ", …" } else { "" }.dimmed()
                ));

                Ok(output)
            }
        }
        _ => Err(anyhow!(
            "Unknown format: '{}'. Use: json, jsonl, raw, text",
            format
        )),
    }
}

fn format_batch(
    texts: &[&str],
    embeddings: &[Vec<f32>],
    format: &str,
    _model: &str,
    _quiet: bool,
) -> Result<String> {
    match format {
        "json" => {
            let output: Vec<_> = texts
                .iter()
                .zip(embeddings.iter())
                .map(|(text, emb)| {
                    serde_json::json!({
                        "text": text,
                        "embedding": emb
                    })
                })
                .collect();
            Ok(format!("{}\n", serde_json::to_string_pretty(&output)?))
        }
        "jsonl" => {
            let mut result = String::new();
            for (text, emb) in texts.iter().zip(embeddings.iter()) {
                let obj = serde_json::json!({
                    "text": text,
                    "embedding": emb
                });
                result.push_str(&serde_json::to_string(&obj)?);
                result.push('\n');
            }
            Ok(result)
        }
        "raw" => {
            let mut result = String::new();
            for emb in embeddings {
                result.push_str(
                    &emb.iter()
                        .map(|f| f.to_string())
                        .collect::<Vec<_>>()
                        .join(" "),
                );
                result.push('\n');
            }
            Ok(result)
        }
        _ => Err(anyhow!(
            "Unknown format: '{}'. Use: json, jsonl, raw",
            format
        )),
    }
}

fn truncate(s: &str, max_len: usize) -> String {
    let s = s.replace('\n', " ");
    if s.len() <= max_len {
        s
    } else {
        format!("{}…", &s[..max_len - 1])
    }
}

#[cfg(test)]
mod tests {
    /// bge-m3 pools its CLS token. `kjarni embed` without `--pooling` gives
    /// the library's vector, which is the CLS one, not the mean.
    #[tokio::test]
    #[ignore = "downloads bge-m3 (2.3 GB)"]
    async fn embed_pools_bge_m3_its_own_way() {
        let text = "sad songs about leaving";
        async fn vector(text: &str, pooling: Option<&str>) -> Vec<f32> {
            embedder_builder("bge-m3", None, true, pooling, false)
                .unwrap()
                .quiet(true)
                .build()
                .await
                .unwrap()
                .embed(text)
                .await
                .unwrap()
        }
        let library = Embedder::builder("bge-m3")
            .quiet(true)
            .build()
            .await
            .unwrap()
            .embed(text)
            .await
            .unwrap();
        let default = vector(text, None).await;
        assert_eq!(default, library);
        assert_eq!(default, vector(text, Some("cls")).await);
        assert_ne!(default, vector(text, Some("mean")).await);
    }

    use super::*;

    #[test]
    fn test_format_single_json() {
        let text = "hello world";
        let embedding = vec![0.1, 0.2, 0.3];
        let model = "test-model";

        let result = format_single(text, &embedding, model, "json", false).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&result).unwrap();

        assert_eq!(parsed["text"], "hello world");
        assert_eq!(parsed["model"], "test-model");
        assert_eq!(parsed["dim"], 3);
        assert_eq!(parsed["embedding"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn test_format_single_jsonl() {
        let text = "hello";
        let embedding = vec![1.0, 2.0, 3.0];

        let result = format_single(text, &embedding, "model", "jsonl", false).unwrap();
        let parsed: Vec<f32> = serde_json::from_str(result.trim()).unwrap();

        assert_eq!(parsed, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_format_single_raw() {
        let text = "test";
        let embedding = vec![0.5, 1.5, 2.5];

        let result = format_single(text, &embedding, "model", "raw", false).unwrap();

        assert_eq!(result.trim(), "0.5 1.5 2.5");
    }

    #[test]
    fn test_format_single_unknown_format() {
        let result = format_single("text", &[0.1], "model", "xml", false);

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Unknown format"));
    }

    #[test]
    fn test_format_batch_json() {
        let texts = vec!["hello", "world"];
        let embeddings = vec![vec![0.1, 0.2], vec![0.3, 0.4]];

        let result = format_batch(&texts, &embeddings, "json", "model", false).unwrap();
        let parsed: Vec<serde_json::Value> = serde_json::from_str(&result).unwrap();

        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0]["text"], "hello");
        assert_eq!(parsed[1]["text"], "world");
    }

    #[test]
    fn test_format_batch_jsonl() {
        let texts = vec!["a", "b"];
        let embeddings = vec![vec![1.0], vec![2.0]];

        let result = format_batch(&texts, &embeddings, "jsonl", "model", false).unwrap();
        let lines: Vec<&str> = result.trim().lines().collect();

        assert_eq!(lines.len(), 2);
    }

    #[test]
    fn test_format_batch_raw() {
        let texts = vec!["x", "y"];
        let embeddings = vec![vec![1.0, 2.0], vec![3.0, 4.0]];

        let result = format_batch(&texts, &embeddings, "raw", "model", false).unwrap();
        let lines: Vec<&str> = result.trim().lines().collect();

        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], "1 2");
        assert_eq!(lines[1], "3 4");
    }
}
