//! `kjarni mcp`: Kjarni's capabilities as tools for AI agents, over the Model
//! Context Protocol on stdio.
//!
//! An agent (Claude Code, Cursor, Claude Desktop, any MCP client) starts this
//! as a subprocess and calls tools: semantic search over a folder of documents
//! or of photos, speech to text, classification, reranking and similarity, all
//! on the user's machine.
//!
//! The protocol is newline-delimited JSON-RPC 2.0. Only the part of MCP a tool
//! server needs is implemented: initialize, ping, tools/list and tools/call.
//! Models load on first use and stay loaded for the session, so only the first
//! call of each kind pays for it.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, bail};
use kjarni::agent::tools::media;
use kjarni::classifier::Classifier;
use kjarni::common::{DownloadPolicy, ensure_model_downloaded};
use kjarni::embedder::Embedder;
use kjarni::folder_search::FolderSearch;
use kjarni::reranker::Reranker;
use kjarni::summarizer::Summarizer;
use kjarni::transcriber::Transcriber;
use kjarni::{ImageIndex, ModelType, SearchMode};
use serde_json::{Value, json};
use tokio::io::AsyncBufReadExt;

/// Protocol versions this server speaks, newest first. A client asking for
/// one of these gets it back; anything else gets the newest.
const PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

/// The embedding model behind `search_folder`. Small and fast, which matters
/// more than the last few points of quality when an agent is waiting.
const SEARCH_MODEL: &str = kjarni::folder_search::DEFAULT_MODEL;
const RERANK_MODEL: &str = "minilm-l6-v2-cross-encoder";
const TRANSCRIBE_MODEL: &str = media::TRANSCRIBE_MODEL;
const CLASSIFY_MODEL: &str = "distilbert-sentiment";
const SUMMARIZE_MODEL: &str = "distilbart-cnn";
/// Parts of a long text `summarize` summarises in one call. About 16,000
/// tokens, a minute or two on a desktop CPU.
const MAX_SUMMARY_PARTS: usize = 16;
const IMAGE_MODEL: ModelType = media::IMAGE_MODEL;

const INSTRUCTIONS: &str = "Kjarni runs AI models locally on the user's machine; nothing leaves it. \
Use search_folder to find passages in a folder of documents or code by meaning, not just by \
exact words; the first search of a folder builds an index, later ones reuse it until files \
change; list_indexes shows those indexes and forget_folder deletes one. Use search_images to find photos in a folder by describing what is in them. Use transcribe for audio files (as text or SRT/VTT subtitles) and write_subtitles to save subtitles next to the audio, summarize to condense a long text or file, classify for sentiment, emotion or toxicity, \
rerank to order candidate passages by relevance to a query, and similarity to compare two \
texts. Models download once on first use.";

pub async fn run() -> Result<()> {
    let mut out = protocol_stdout();
    let mut server = Server::default();
    let mut lines = tokio::io::BufReader::new(tokio::io::stdin()).lines();

    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(&line) {
            Ok(message) => server.handle(&message).await,
            Err(e) => Some(error_response(
                Value::Null,
                -32700,
                &format!("parse error: {e}"),
            )),
        };
        if let Some(response) = response {
            writeln!(out, "{response}")?;
            out.flush()?;
        }
    }
    Ok(())
}

/// Where protocol messages go. Anything else the process prints, a library's
/// progress line or a download notice, would corrupt the stream, so stdout
/// itself is pointed at stderr and the protocol keeps a private copy of the
/// original.
#[cfg(unix)]
fn protocol_stdout() -> Box<dyn Write + Send> {
    use std::os::fd::FromRawFd;
    // SAFETY: plain descriptor duplication on 0..2, which this process owns.
    unsafe {
        let saved = libc::dup(1);
        if saved >= 0 && libc::dup2(2, 1) >= 0 {
            return Box::new(std::fs::File::from_raw_fd(saved));
        }
    }
    Box::new(std::io::stdout())
}

/// On Windows the library's output is kept quiet instead: every model is
/// built with `quiet`, and downloads are the one remaining source of output.
#[cfg(not(unix))]
fn protocol_stdout() -> Box<dyn Write + Send> {
    Box::new(std::io::stdout())
}

#[derive(Default)]
struct Server {
    folders: Folders,
    embedder: Option<Embedder>,
    reranker: Option<Reranker>,
    transcriber: Option<Transcriber>,
    images: Option<ImageIndex>,
    classifiers: HashMap<String, Classifier>,
    summarizers: HashMap<String, Summarizer>,
}

/// `search_folder`'s searches, reranked on request.
struct Folders(FolderSearch);

impl Default for Folders {
    fn default() -> Self {
        Self(FolderSearch::new().reranker(RERANK_MODEL))
    }
}

impl Server {
    /// Answers one message. Notifications get no response.
    async fn handle(&mut self, message: &Value) -> Option<Value> {
        let id = message.get("id").cloned()?;
        let method = message
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let params = message.get("params").cloned().unwrap_or(Value::Null);

        let result = match method {
            "initialize" => Ok(initialize(&params)),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tools() })),
            "tools/call" => Ok(self.call(&params).await),
            _ => Err((-32601, format!("method not found: {method}"))),
        };
        Some(match result {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err((code, message)) => error_response(id, code, &message),
        })
    }

    /// Runs a tool. Failures are results with `isError`, as MCP asks, so the
    /// agent sees what went wrong and can correct its call.
    async fn call(&mut self, params: &Value) -> Value {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let outcome = match name {
            "search_folder" => self.search_folder(&args).await,
            "search_images" => self.search_images(&args).await,
            "transcribe" => self.transcribe(&args).await,
            "write_subtitles" => self.write_subtitles(&args).await,
            "summarize" => self.summarize(&args).await,
            "classify" => self.classify(&args).await,
            "rerank" => self.rerank(&args).await,
            "similarity" => self.similarity(&args).await,
            "list_indexes" => self.list_indexes(),
            "forget_folder" => self.forget_folder(&args).await,
            _ => Err(anyhow!("unknown tool: {name}")),
        };
        match outcome {
            Ok(text) => json!({ "content": [{ "type": "text", "text": text }] }),
            Err(e) => {
                json!({ "content": [{ "type": "text", "text": format!("{e:#}") }], "isError": true })
            }
        }
    }

    async fn search_folder(&mut self, args: &Value) -> Result<String> {
        let folder = PathBuf::from(string(args, "path")?);
        let query = string(args, "query")?;
        let mode: SearchMode = optional_string(args, "mode")
            .unwrap_or("hybrid")
            .parse()
            .map_err(|e: String| anyhow!(e))?;
        let top_k = args
            .get("top_k")
            .and_then(Value::as_u64)
            .unwrap_or(5)
            .clamp(1, 50) as usize;
        let rerank = args.get("rerank").and_then(Value::as_bool).unwrap_or(false);

        let found = self
            .folders
            .0
            .search_with(&folder, query, top_k, mode, rerank)
            .await?;

        let mut text = String::new();
        if let Some(update) = &found.update {
            text.push_str(&format!(
                "({} for this search.)\n\n",
                update.describe(&found.indexed_folder)
            ));
        }
        if found.results.is_empty() {
            text.push_str("No matching passages.");
        }
        for (i, hit) in found.results.iter().enumerate() {
            let page = hit.page.map(|p| format!(", page {p}")).unwrap_or_default();
            text.push_str(&format!(
                "{}. {}{page}  (score {:.3})\n{}\n\n",
                i + 1,
                hit.source.display(),
                hit.score,
                clip(hit.text.trim(), 800)
            ));
        }
        Ok(text.trim_end().to_string())
    }

    fn list_indexes(&self) -> Result<String> {
        let indexes = self.folders.0.indexes()?;
        if indexes.is_empty() {
            return Ok("No folder has been indexed yet; search_folder indexes a folder on its first search.".into());
        }
        let lines: Vec<String> = indexes
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let folder = x.folder.as_ref().map_or_else(
                    || format!("(folder not recorded; index {})", x.index.display()),
                    |f| {
                        let gone = if f.is_dir() {
                            ""
                        } else {
                            " (folder no longer exists)"
                        };
                        format!("{}{gone}", f.display())
                    },
                );
                let updated = chrono::DateTime::from_timestamp(x.updated as i64, 0)
                    .map_or_else(String::new, |t| t.format("%Y-%m-%d %H:%M UTC").to_string());
                format!(
                    "{}. {folder}\n   {} passages, {:.1} MB, {}, updated {updated}",
                    i + 1,
                    x.documents,
                    x.bytes as f64 / 1e6,
                    x.model
                )
            })
            .collect();
        Ok(lines.join("\n"))
    }

    async fn forget_folder(&mut self, args: &Value) -> Result<String> {
        let folder = PathBuf::from(string(args, "path")?);
        if !folder.is_absolute() {
            bail!("path must be absolute: {}", folder.display());
        }
        Ok(if self.folders.0.forget(&folder).await? {
            format!(
                "Deleted the index of {}. Its files were not touched; the next search_folder there indexes it again.",
                folder.display()
            )
        } else {
            format!(
                "{} has no index of its own. list_indexes shows the folders that do.",
                folder.display()
            )
        })
    }

    async fn search_images(&mut self, args: &Value) -> Result<String> {
        let folder = PathBuf::from(string(args, "path")?);
        let folder = folder
            .canonicalize()
            .with_context(|| format!("cannot open {}", folder.display()))?;
        if !folder.is_dir() {
            bail!("{} is not a folder", folder.display());
        }
        let query = string(args, "query")?;
        let top_k = args
            .get("top_k")
            .and_then(Value::as_u64)
            .unwrap_or(5)
            .clamp(1, 50) as usize;

        if self.images.is_none() {
            let dir = ensure_model_downloaded(IMAGE_MODEL, None, DownloadPolicy::IfMissing, true)
                .await
                .context("downloading CLIP")?;
            self.images = Some(ImageIndex::load(&dir).context("loading CLIP")?);
        }
        let images = self.images.as_mut().expect("loaded above");

        // Seconds per hundred photos on the CPU the first time: keep it off
        // the runtime's other threads, as transcribe does.
        tokio::task::block_in_place(|| media::search_photos(images, &folder, query, top_k))
    }

    async fn transcribe(&mut self, args: &Value) -> Result<String> {
        let format = SubtitleFormat::from_args(args, "text")?;
        let path = PathBuf::from(string(args, "path")?);
        let result = self.run_transcriber(&path).await?;
        Ok(match format {
            None => media::transcript_text(&result),
            Some(format) => format.render(&result),
        })
    }

    async fn write_subtitles(&mut self, args: &Value) -> Result<String> {
        let format = SubtitleFormat::from_args(args, "srt")?.expect("srt by default");
        let path = PathBuf::from(string(args, "path")?);
        let output = match optional_string(args, "output_path") {
            Some(output) => PathBuf::from(output),
            None => path.with_extension(format.extension()),
        };
        if !output.is_absolute() {
            bail!("output_path must be an absolute path");
        }
        if output == path {
            bail!("output_path is the media file itself");
        }
        let overwrite = args.get("overwrite").and_then(Value::as_bool) == Some(true);
        if output.exists() && !overwrite {
            bail!(
                "{} already exists; pass overwrite: true to replace it",
                output.display()
            );
        }
        match output.parent() {
            Some(dir) if dir.is_dir() => {}
            _ => bail!("the folder for {} does not exist", output.display()),
        }
        let result = self.run_transcriber(&path).await?;
        let subtitles = format.render(&result);
        std::fs::write(&output, &subtitles)
            .with_context(|| format!("could not write {}", output.display()))?;
        Ok(format!(
            "Wrote {} subtitles to {}. Language: {}. Duration: {:.0} s.",
            format.extension(),
            output.display(),
            result.language,
            result.duration_secs
        ))
    }

    /// Transcribes a file with the server's Whisper, loading it on first use.
    async fn run_transcriber(
        &mut self,
        path: &std::path::Path,
    ) -> Result<kjarni::transcriber::TranscriptionResult> {
        if !path.is_file() {
            bail!("{} is not a file", path.display());
        }
        if self.transcriber.is_none() {
            self.transcriber = Some(
                Transcriber::builder(TRANSCRIBE_MODEL)
                    .quiet()
                    .build()
                    .await?,
            );
        }
        let transcriber = self.transcriber.as_ref().expect("built above");
        // Minutes of work on the CPU: run it where it will not stall the
        // runtime's other threads.
        Ok(tokio::task::block_in_place(|| {
            transcriber.transcribe_file(path)
        })?)
    }

    async fn summarize(&mut self, args: &Value) -> Result<String> {
        let text = match (optional_string(args, "text"), optional_string(args, "path")) {
            (Some(text), None) => text.to_string(),
            (None, Some(path)) => {
                let path = PathBuf::from(path);
                if !path.is_file() {
                    bail!("{} is not a file", path.display());
                }
                kjarni::read_text(&path).with_context(|| {
                    format!(
                        "cannot read {}; summarize reads PDFs and UTF-8 text files such as txt, md or source code, not Word documents",
                        path.display()
                    )
                })?
            }
            (Some(_), Some(_)) => bail!("give text or path, not both"),
            (None, None) => bail!("missing argument: text or path"),
        };
        if text.trim().is_empty() {
            bail!("there is no text to summarize");
        }
        let model = optional_string(args, "model")
            .unwrap_or(SUMMARIZE_MODEL)
            .to_string();
        if !self.summarizers.contains_key(&model) {
            let summarizer = Summarizer::builder(&model).quiet().build().await?;
            self.summarizers.insert(model.clone(), summarizer);
        }
        let summarizer = &self.summarizers[&model];

        // Room for the special tokens the count already includes, and for
        // tokenizing a part on its own coming out a little longer.
        let budget = summarizer.max_input_tokens().saturating_sub(16).max(64);
        let parts = split_for_model(&text, budget, |t| summarizer.count_tokens(t));
        if parts.len() == 1 {
            return Ok(summarizer.summarize(&parts[0]).await?.trim().to_string());
        }

        let done = parts.len().min(MAX_SUMMARY_PARTS);
        let mut out = format!(
            "The text is about {} tokens, more than {model} reads at once ({}), so it was split into {} parts and each was summarised on its own, in order.",
            summarizer.count_tokens(&text),
            summarizer.max_input_tokens(),
            parts.len()
        );
        if done < parts.len() {
            out.push_str(&format!(
                " Only the first {done} were summarised; the rest, from \"{}\" on, were not. Pass that part as text to summarize it.",
                clip(parts[done].trim(), 80)
            ));
        }
        out.push('\n');
        for (i, part) in parts[..done].iter().enumerate() {
            let summary = summarizer.summarize(part).await?;
            out.push_str(&format!("\n{}. {}", i + 1, summary.trim()));
        }
        Ok(out)
    }

    async fn classify(&mut self, args: &Value) -> Result<String> {
        let text = string(args, "text")?;
        let model = optional_string(args, "model")
            .unwrap_or(CLASSIFY_MODEL)
            .to_string();
        if !self.classifiers.contains_key(&model) {
            let classifier = Classifier::builder(model.clone())
                .quiet(true)
                .build()
                .await?;
            self.classifiers.insert(model.clone(), classifier);
        }
        let result = self.classifiers[&model].classify(text).await?;
        let scores: Vec<String> = result
            .all_scores
            .iter()
            .map(|(label, score)| format!("{label}: {:.3}", score))
            .collect();
        Ok(format!(
            "{} ({:.3})\nAll: {}",
            result.label,
            result.score,
            scores.join(", ")
        ))
    }

    async fn rerank(&mut self, args: &Value) -> Result<String> {
        let query = string(args, "query")?;
        let documents: Vec<String> = args
            .get("documents")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("documents must be an array of strings"))?
            .iter()
            .map(|d| {
                d.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| anyhow!("documents must be strings"))
            })
            .collect::<Result<_>>()?;
        if documents.is_empty() {
            bail!("documents is empty");
        }
        if self.reranker.is_none() {
            self.reranker = Some(Reranker::builder(RERANK_MODEL).quiet(true).build().await?);
        }
        let refs: Vec<&str> = documents.iter().map(String::as_str).collect();
        let ranked = self
            .reranker
            .as_ref()
            .expect("built above")
            .rerank(query, &refs)
            .await?;
        let lines: Vec<String> = ranked
            .iter()
            .enumerate()
            .map(|(rank, r)| {
                format!(
                    "{}. [{}] relevance {:.3}: {}",
                    rank + 1,
                    r.index,
                    r.probability(),
                    clip(&documents[r.index], 200)
                )
            })
            .collect();
        Ok(lines.join("\n"))
    }

    async fn similarity(&mut self, args: &Value) -> Result<String> {
        let a = string(args, "a")?;
        let b = string(args, "b")?;
        if self.embedder.is_none() {
            self.embedder = Some(Embedder::builder(SEARCH_MODEL).quiet(true).build().await?);
        }
        let score = self
            .embedder
            .as_ref()
            .expect("built above")
            .similarity(a, b)
            .await?;
        Ok(format!("{score:.4}"))
    }
}

fn initialize(params: &Value) -> Value {
    let requested = params
        .get("protocolVersion")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let version = PROTOCOL_VERSIONS
        .iter()
        .find(|v| **v == requested)
        .unwrap_or(&PROTOCOL_VERSIONS[0]);
    json!({
        "protocolVersion": version,
        "capabilities": { "tools": { "listChanged": false } },
        "serverInfo": { "name": "kjarni", "title": "Kjarni", "version": env!("CARGO_PKG_VERSION") },
        "instructions": INSTRUCTIONS,
    })
}

fn tools() -> Value {
    json!([
        {
            "name": "search_folder",
            "title": "Search a folder by meaning",
            "description": "Find the passages in a folder of documents or code (PDF, txt, md, source code, json, yaml, html, ...) that best match a query, by meaning as well as by keyword. Runs locally. The first search of a folder indexes it, which takes seconds to minutes depending on its size; later searches reuse the index until files change, and a folder inside an indexed one uses that index. Build output, dependencies and hidden folders are skipped. A folder with more than 10,000 documents is refused with its largest subfolders, to search one of those instead. Returns the passages best first, each with its file, its page for a PDF, and score. PDFs are read from their text layer; scanned PDFs without one are skipped. For photos use search_images; to order passages you already have, use rerank.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Absolute path of the folder to search, subfolders included." },
                    "query": { "type": "string", "description": "What to find, in natural language or keywords." },
                    "mode": { "type": "string", "enum": ["hybrid", "semantic", "keyword"], "description": "hybrid (default) combines meaning and keywords; semantic is meaning only; keyword is BM25 only." },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 50, "description": "How many passages to return. Default 5." },
                    "rerank": { "type": "boolean", "description": "Reorder results with a cross-encoder for better precision. Slower. Default false." }
                },
                "required": ["path", "query"]
            },
            "annotations": { "readOnlyHint": true, "openWorldHint": false }
        },
        {
            "name": "list_indexes",
            "title": "List folder indexes",
            "description": "List the folders search_folder has indexed on this machine. Returns each folder with its passage count, size on disk, embedding model and when it was last updated, most recent first, and marks folders that no longer exist. Reads nothing but the index cache. To delete one use forget_folder; to search one use search_folder.",
            "inputSchema": { "type": "object", "properties": {} },
            "annotations": { "readOnlyHint": true, "openWorldHint": false }
        },
        {
            "name": "forget_folder",
            "title": "Delete a folder's index",
            "description": "Delete the search index search_folder built for a folder, for example after the folder was moved or renamed, or to free disk space. Only the index in Kjarni's cache is deleted; the folder and its files are never touched, and the next search_folder there indexes it again. Returns whether there was an index to delete. A folder searched through the index of a folder containing it has no index of its own: forget that containing folder, as list_indexes shows it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Absolute path of the folder whose index to delete, as list_indexes shows it; it may no longer exist." }
                },
                "required": ["path"]
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false }
        },
        {
            "name": "search_images",
            "title": "Find photos by description",
            "description": "Find the photos in a folder that best match a description, such as \"a dog on a beach\" or \"receipt from a restaurant\", with CLIP, locally. Photos are never uploaded. JPEG and PNG, subfolders included; iPhone HEIC photos are not read. The first search of a folder embeds every photo, about 20 ms each on a desktop CPU; later searches reuse that until files change. Returns the photos' paths best first, with scores that are only meaningful as a ranking. For text in documents or code use search_folder.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Absolute path of the folder of photos." },
                    "query": { "type": "string", "description": "What the photo shows, in natural language." },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 50, "description": "How many photos to return. Default 5." }
                },
                "required": ["path", "query"]
            },
            "annotations": { "readOnlyHint": true, "openWorldHint": false }
        },
        {
            "name": "transcribe",
            "title": "Transcribe audio",
            "description": "Speech to text from an audio file, with Whisper (whisper-small), locally. Detects the language. Returns the language, the duration and the transcript as one line per segment, each starting with its time ([mm:ss]). With format srt or vtt it returns subtitles instead. Takes roughly a tenth of the recording's length on a desktop CPU; the model (1.5 GB) downloads on first use. For a video, extract its audio to one of the formats below first. The transcript is text, so classify, similarity and rerank take it from there. To save subtitles to a file without returning them, use write_subtitles.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Absolute path of a wav, mp3, flac or ogg file." },
                    "format": { "type": "string", "enum": ["text", "srt", "vtt"], "description": "text (default): language, duration and one timed line per segment. srt or vtt: SubRip or WebVTT subtitles." }
                },
                "required": ["path"]
            },
            "annotations": { "readOnlyHint": true, "openWorldHint": false }
        },
        {
            "name": "write_subtitles",
            "title": "Write subtitles for audio",
            "description": "Transcribe an audio file with Whisper (whisper-small), locally, and write the subtitles to a file, by default next to the audio with the same name and a .srt or .vtt extension. The subtitles are not returned, so a long recording costs nothing in the conversation. Refuses to replace an existing file unless overwrite is true. Returns the path written, the detected language and the duration. Takes roughly a tenth of the recording's length on a desktop CPU. To read the transcript instead, use transcribe.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Absolute path of a wav, mp3, flac or ogg file." },
                    "format": { "type": "string", "enum": ["srt", "vtt"], "description": "srt (default) or vtt." },
                    "output_path": { "type": "string", "description": "Absolute path to write to. Default: the audio's path with .srt or .vtt." },
                    "overwrite": { "type": "boolean", "description": "Replace output_path if it exists. Default false." }
                },
                "required": ["path"]
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false }
        },
        {
            "name": "summarize",
            "title": "Summarize text",
            "description": "Condense a long text or a text file into a few sentences, locally, with a BART model trained on news summaries, so the whole document need not go into the conversation. Give text or path, not both. The model reads about 1,000 tokens (some 700 words) at a time, so a longer text is split at paragraph and sentence boundaries and each part summarised in order; up to 16 parts, and the result says when it split or stopped. Returns the summary, or a numbered summary per part. The summary reuses the text's own sentences and can drop details: to find a specific passage use search_folder instead. The model downloads on first use (1.2 GB for distilbart-cnn) and takes seconds per part on a desktop CPU.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "The text to summarize: paragraphs to a long document. English." },
                    "path": { "type": "string", "description": "Absolute path of a file to summarize instead of text: a PDF with a text layer, or a UTF-8 text file such as txt, md or source code. Word documents are not read." },
                    "model": { "type": "string", "enum": ["distilbart-cnn", "bart-large-cnn"], "description": "distilbart-cnn (default): faster. bart-large-cnn: the full model, slower and a little more accurate." }
                }
            },
            "annotations": { "readOnlyHint": true, "openWorldHint": false }
        },
        {
            "name": "classify",
            "title": "Classify text",
            "description": "Classify a text's sentiment, emotion or toxicity, locally, with a small model chosen by `model`. Returns the top label with its score from 0 to 1, then every label's score. Use it to label one text; to compare two texts use similarity, and to order passages by relevance use rerank. Each model downloads on first use (90-700 MB) and then answers in milliseconds.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "The text to classify: a sentence to a few paragraphs. English, except for bert-sentiment-multilingual." },
                    "model": { "type": "string", "enum": ["distilbert-sentiment", "roberta-sentiment", "roberta-emotions", "distilroberta-emotion", "toxic-bert", "bert-sentiment-multilingual"], "description": "Which classifier. distilbert-sentiment (default): positive or negative, fastest. roberta-sentiment: negative, neutral or positive, tuned on social media. distilroberta-emotion: 7 emotions (anger, disgust, fear, joy, neutral, sadness, surprise). roberta-emotions: 28 finer emotions, several can apply at once. toxic-bert: toxic, severe_toxic, obscene, threat, insult, identity_hate, each scored on its own. bert-sentiment-multilingual: 1 to 5 stars, for English, German, French, Spanish, Italian and Dutch." }
                },
                "required": ["text"]
            },
            "annotations": { "readOnlyHint": true, "openWorldHint": false }
        },
        {
            "name": "rerank",
            "title": "Rank passages by relevance",
            "description": "Order passages you already have by how well each answers a query, with a cross-encoder, locally. Returns every passage best first, each with its original index in documents, a relevance from 0 to 1 and its start. Use it on search results or a shortlist of tens of passages; to find passages in files use search_folder, and to score just two texts use similarity. Slower per passage than similarity but more precise.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "The question or need the passages should answer." },
                    "documents": { "type": "array", "items": { "type": "string" }, "minItems": 1, "description": "The candidate passages, each a sentence to a few paragraphs; longer ones are cut off." }
                },
                "required": ["query", "documents"]
            },
            "annotations": { "readOnlyHint": true, "openWorldHint": false }
        },
        {
            "name": "similarity",
            "title": "Compare two texts",
            "description": "Score how close two texts are in meaning, locally. Returns a cosine between -1 and 1; above about 0.6 usually means the same topic. The order of the two does not matter. Use it to check a pair, such as whether two notes say the same thing; to order many passages against a query use rerank, and to find passages in files use search_folder. Texts longer than a few paragraphs are cut off.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "a": { "type": "string", "description": "The first text." },
                    "b": { "type": "string", "description": "The second text." }
                },
                "required": ["a", "b"]
            },
            "annotations": { "readOnlyHint": true, "openWorldHint": false }
        }
    ])
}

/// Subtitles `transcribe` returns and `write_subtitles` writes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SubtitleFormat {
    Srt,
    Vtt,
}

impl SubtitleFormat {
    /// The `format` argument: `None` for plain text, which only `transcribe`
    /// accepts (its default is "text"; `write_subtitles`' is "srt").
    fn from_args(args: &Value, default: &str) -> Result<Option<Self>> {
        match optional_string(args, "format").unwrap_or(default) {
            "text" if default == "text" => Ok(None),
            "srt" => Ok(Some(Self::Srt)),
            "vtt" => Ok(Some(Self::Vtt)),
            other if default == "text" => bail!("format must be text, srt or vtt, not '{other}'"),
            other => bail!("format must be srt or vtt, not '{other}'"),
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Srt => "srt",
            Self::Vtt => "vtt",
        }
    }

    fn render(self, result: &kjarni::transcriber::TranscriptionResult) -> String {
        match self {
            Self::Srt => result.to_srt(),
            Self::Vtt => result.to_vtt(),
        }
    }
}

fn error_response(id: Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

fn string<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    optional_string(args, key).ok_or_else(|| anyhow!("missing argument: {key}"))
}

fn optional_string<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

/// `text` cut into parts of at most `budget` tokens as `count` measures them,
/// at paragraph breaks where it can, then at sentence ends, then between words.
fn split_for_model(text: &str, budget: usize, count: impl Fn(&str) -> usize) -> Vec<String> {
    fn pieces(
        text: &str,
        budget: usize,
        count: &dyn Fn(&str) -> usize,
        level: usize,
    ) -> Vec<String> {
        if count(text) <= budget || level == 3 {
            return vec![text.to_string()];
        }
        let units: Vec<String> = match level {
            0 => text.split("\n\n").map(str::to_string).collect(),
            1 => text
                .split_inclusive(['.', '!', '?', '\n'])
                .map(str::to_string)
                .collect(),
            _ => text.split_inclusive(' ').map(str::to_string).collect(),
        };
        let units: Vec<String> = units
            .into_iter()
            .flat_map(|u| pieces(&u, budget, count, level + 1))
            .collect();
        let joiner = if level == 0 { "\n\n" } else { "" };
        let mut out: Vec<String> = Vec::new();
        for unit in units {
            if unit.trim().is_empty() {
                continue;
            }
            if let Some(last) = out.last_mut() {
                let joined = format!("{last}{joiner}{unit}");
                if count(&joined) <= budget {
                    *last = joined;
                    continue;
                }
            }
            out.push(unit);
        }
        out
    }
    pieces(text, budget, &count, 0)
}

fn clip(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let cut: String = text.chars().take(max_chars).collect();
    format!("{}…", cut.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    async fn ask(server: &mut Server, message: Value) -> Value {
        server
            .handle(&message)
            .await
            .expect("a request gets a response")
    }

    #[tokio::test]
    async fn speaks_the_protocol_handshake() {
        let mut server = Server::default();
        let init = ask(
            &mut server,
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"t","version":"1"}}}),
        )
        .await;
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(init["result"]["serverInfo"]["name"], "kjarni");
        assert!(init["result"]["capabilities"]["tools"].is_object());

        // An unknown version gets the newest one this server speaks.
        let init = ask(&mut server, json!({"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"1999-01-01"}})).await;
        assert_eq!(init["result"]["protocolVersion"], PROTOCOL_VERSIONS[0]);

        // Notifications get no answer; ping gets an empty one.
        assert!(
            server
                .handle(&json!({"jsonrpc":"2.0","method":"notifications/initialized"}))
                .await
                .is_none()
        );
        assert_eq!(
            ask(
                &mut server,
                json!({"jsonrpc":"2.0","id":"p","method":"ping"})
            )
            .await["result"],
            json!({})
        );

        let unknown = ask(
            &mut server,
            json!({"jsonrpc":"2.0","id":3,"method":"resources/list"}),
        )
        .await;
        assert_eq!(unknown["error"]["code"], -32601);
    }

    #[tokio::test]
    async fn lists_tools_with_schemas() {
        let mut server = Server::default();
        let list = ask(
            &mut server,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        )
        .await;
        let tools = list["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(
            names,
            [
                "search_folder",
                "list_indexes",
                "forget_folder",
                "search_images",
                "transcribe",
                "write_subtitles",
                "summarize",
                "classify",
                "rerank",
                "similarity"
            ]
        );
        for tool in tools {
            let name = &tool["name"];
            assert_eq!(tool["inputSchema"]["type"], "object", "{name}");
            let description = tool["description"].as_str().unwrap();
            assert!(description.len() > 100, "{name}: describe it fully");
            // Every tool says what it returns and points to the sibling to
            // use instead, which is how agents choose between them.
            assert!(description.contains("Returns"), "{name}: what it returns");
            assert!(
                names
                    .iter()
                    .any(|other| other != name && description.contains(other)),
                "{name}: names another tool to use instead"
            );
            for (param, schema) in tool["inputSchema"]["properties"].as_object().unwrap() {
                assert!(
                    schema["description"].as_str().is_some_and(|d| d.len() > 10),
                    "{name}.{param} has no description"
                );
            }
        }
    }

    /// Bad arguments are the agent's to fix, so they come back as a tool
    /// result it can read, not as a protocol error.
    #[tokio::test]
    async fn tool_errors_are_results_the_agent_can_read() {
        let mut server = Server::default();
        let r = ask(&mut server, json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"search_folder","arguments":{"query":"x"}}})).await;
        assert_eq!(r["result"]["isError"], true);
        assert!(
            r["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("missing argument: path")
        );

        let r = ask(
            &mut server,
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"nope"}}),
        )
        .await;
        assert_eq!(r["result"]["isError"], true);
    }

    /// A folder search_folder indexed is listed, then forgotten through the
    /// tools, leaving its files alone.
    #[tokio::test(flavor = "multi_thread")]
    async fn lists_and_forgets_folder_indexes() {
        let cache = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let notes = dir.path().canonicalize().unwrap();
        std::fs::write(
            notes.join("boat.md"),
            "The ferry leaves the harbour at nine.",
        )
        .unwrap();
        let mut server = Server {
            folders: Folders(FolderSearch::new().cache_dir(cache.path())),
            ..Server::default()
        };
        let call = |name: &str, args: Value| json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":name,"arguments":args}});
        let text = |r: &Value| {
            r["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .to_string()
        };

        let empty = ask(&mut server, call("list_indexes", json!({}))).await;
        assert!(
            text(&empty).starts_with("No folder has been indexed"),
            "{}",
            text(&empty)
        );

        server
            .search_folder(&json!({ "path": notes, "query": "ferry" }))
            .await
            .unwrap();
        let listed = text(&ask(&mut server, call("list_indexes", json!({}))).await);
        assert!(
            listed.starts_with(&format!("1. {}\n", notes.display())),
            "{listed}"
        );
        assert!(
            listed.contains("1 passages") && listed.contains("minilm-l6-v2"),
            "{listed}"
        );

        let forgot = ask(&mut server, call("forget_folder", json!({ "path": notes }))).await;
        assert!(
            text(&forgot).starts_with("Deleted the index of"),
            "{}",
            text(&forgot)
        );
        assert!(notes.join("boat.md").exists());
        let again = ask(&mut server, call("forget_folder", json!({ "path": notes }))).await;
        assert!(
            text(&again).contains("has no index of its own"),
            "{}",
            text(&again)
        );
        let relative = ask(
            &mut server,
            call("forget_folder", json!({ "path": "notes" })),
        )
        .await;
        assert_eq!(relative["result"]["isError"], true);
        let after = text(&ask(&mut server, call("list_indexes", json!({}))).await);
        assert!(after.starts_with("No folder has been indexed"), "{after}");
    }

    /// A second search after files change updates the index rather than
    /// rebuilding it, and finds what was written since.
    #[tokio::test(flavor = "multi_thread")]
    async fn search_folder_follows_edits_to_the_folder() {
        let dir = tempfile::tempdir().unwrap();
        let notes = dir.path().canonicalize().unwrap();
        std::fs::write(
            notes.join("boat.md"),
            "The ferry leaves the harbour at nine.",
        )
        .unwrap();
        std::fs::write(notes.join("bread.md"), "Knead the dough and let it rise.").unwrap();
        let mut server = Server::default();
        let search = |q: &str| json!({ "path": notes, "query": q, "top_k": 1 });

        let first = server
            .search_folder(&search("when does the ferry go"))
            .await
            .unwrap();
        assert!(first.starts_with("(Indexed "), "{first}");
        assert!(first.contains("boat.md"), "{first}");

        let unchanged = server.search_folder(&search("baking")).await.unwrap();
        assert!(unchanged.starts_with("1. "), "{unchanged}");

        std::fs::write(
            notes.join("bread.md"),
            "Rye bread needs a sourdough starter.",
        )
        .unwrap();
        std::fs::write(notes.join("bike.md"), "Pump the bicycle tyres every week.").unwrap();
        let updated = server
            .search_folder(&search("sourdough starter"))
            .await
            .unwrap();
        assert!(updated.contains("1 new, 1 changed, 0 removed"), "{updated}");
        assert!(
            updated.contains("bread.md") && updated.contains("Rye bread"),
            "{updated}"
        );

        std::fs::remove_file(notes.join("boat.md")).unwrap();
        let removed = server
            .search_folder(&search("ferry harbour"))
            .await
            .unwrap();
        assert!(removed.contains("0 new, 0 changed, 1 removed"), "{removed}");
        assert!(!removed.contains("boat.md"), "{removed}");
    }

    /// Four test photos, one subject each. Each description must put its own
    /// photo first, and a second search reuses the saved vectors.
    #[tokio::test(flavor = "multi_thread")]
    async fn search_images_finds_photos_by_description() {
        let photos = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/clip/photos");
        let photos = photos.canonicalize().unwrap();
        let mut server = Server::default();
        for (query, expected) in [
            ("a red car", "red_car.png"),
            ("snow on a mountain", "snowy_mountain.png"),
            ("a sunny beach", "beach_holiday.png"),
            ("trees in a forest", "deep_forest.png"),
        ] {
            let text = server
                .search_images(&json!({ "path": photos, "query": query, "top_k": 1 }))
                .await
                .unwrap();
            let first = text.lines().last().unwrap();
            assert!(
                first.starts_with("1. ") && first.contains(expected),
                "{query}: {text}"
            );
        }
        let again = server
            .search_images(&json!({ "path": photos, "query": "a red car" }))
            .await
            .unwrap();
        assert!(!again.contains("Indexed"), "{again}");
        assert_eq!(again.lines().count(), 4, "{again}");
    }

    #[test]
    fn helpers() {
        assert_eq!(clip("abcdef", 3), "abc…");
    }

    fn words(t: &str) -> usize {
        t.split_whitespace().count()
    }

    #[test]
    fn short_text_is_one_part() {
        assert_eq!(
            split_for_model("one two three", 10, words),
            ["one two three"]
        );
    }

    #[test]
    fn long_text_splits_at_paragraphs_first() {
        let text = "a b c d\n\ne f g\n\nh i j k l";
        let parts = split_for_model(text, 7, words);
        assert_eq!(parts, ["a b c d\n\ne f g", "h i j k l"]);
    }

    #[test]
    fn a_long_paragraph_splits_at_sentences_then_words() {
        let text = "One two three. Four five six. Seven eight nine ten eleven twelve thirteen.";
        let parts = split_for_model(text, 6, words);
        assert!(parts.iter().all(|p| words(p) <= 6), "{parts:?}");
        assert_eq!(parts[0], "One two three. Four five six.");
        // Nothing is lost or reordered.
        assert_eq!(parts.iter().map(|p| words(p)).sum::<usize>(), words(text));
        assert_eq!(parts.last().unwrap().trim(), "thirteen.");
    }

    #[test]
    fn subtitle_formats_follow_each_tools_default() {
        let f = |v: Value, default| SubtitleFormat::from_args(&v, default);
        assert_eq!(f(json!({}), "text").unwrap(), None);
        assert_eq!(
            f(json!({"format": "vtt"}), "text").unwrap(),
            Some(SubtitleFormat::Vtt)
        );
        assert_eq!(f(json!({}), "srt").unwrap(), Some(SubtitleFormat::Srt));
        assert!(f(json!({"format": "text"}), "srt").is_err());
        assert!(f(json!({"format": "docx"}), "text").is_err());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn write_subtitles_checks_where_it_writes_before_transcribing() {
        let dir = tempfile::tempdir().unwrap();
        let audio = dir.path().join("talk.wav");
        std::fs::write(&audio, b"not audio").unwrap();
        std::fs::write(dir.path().join("talk.srt"), b"keep me").unwrap();
        let mut server = Server::default();
        for (args, error) in [
            (json!({"path": audio}), "already exists; pass overwrite"),
            (
                json!({"path": audio, "output_path": "talk.srt"}),
                "absolute path",
            ),
            (
                json!({"path": audio, "output_path": audio}),
                "the media file itself",
            ),
            (
                json!({"path": audio, "output_path": dir.path().join("no/such/x.srt")}),
                "does not exist",
            ),
            (json!({"path": audio, "format": "text"}), "srt or vtt"),
        ] {
            let r = ask(&mut server, json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"write_subtitles","arguments":args}})).await;
            assert_eq!(r["result"]["isError"], true, "{args}");
            let text = r["result"]["content"][0]["text"].as_str().unwrap();
            assert!(text.contains(error), "{args}: {text}");
        }
        // Nothing was replaced.
        assert_eq!(
            std::fs::read(dir.path().join("talk.srt")).unwrap(),
            b"keep me"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn transcribe_returns_subtitles_and_write_subtitles_saves_them() {
        let whisper = ModelType::from_cli_name(TRANSCRIBE_MODEL)
            .is_some_and(|m| m.is_downloaded(&kjarni::registry::cache_dir()));
        if !whisper {
            eprintln!("skipping: {TRANSCRIBE_MODEL} is not downloaded");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let audio = dir.path().join("speech.wav");
        std::fs::copy(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../kjarni/tests/fixtures/speech.wav"
            ),
            &audio,
        )
        .unwrap();
        let mut server = Server::default();
        let call = |name: &str, args: Value| json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":name,"arguments":args}});

        let r = ask(
            &mut server,
            call("transcribe", json!({"path": audio, "format": "vtt"})),
        )
        .await;
        let vtt = r["result"]["content"][0]["text"].as_str().unwrap();
        assert!(vtt.starts_with("WEBVTT"), "{vtt}");
        assert!(vtt.contains(" --> "), "{vtt}");

        let r = ask(&mut server, call("write_subtitles", json!({"path": audio}))).await;
        let text = r["result"]["content"][0]["text"].as_str().unwrap();
        let srt_path = dir.path().join("speech.srt");
        assert!(text.contains(&srt_path.display().to_string()), "{text}");
        let srt = std::fs::read_to_string(&srt_path).unwrap();
        assert!(srt.starts_with("1\n00:00:"), "{srt}");
        assert!(srt.contains(" --> "), "{srt}");
    }

    fn summarizer_downloaded() -> bool {
        ModelType::from_cli_name(SUMMARIZE_MODEL)
            .is_some_and(|m| m.is_downloaded(&kjarni::registry::cache_dir()))
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn summarize_reads_text_and_files_and_splits_long_ones() {
        if !summarizer_downloaded() {
            eprintln!("skipping: {SUMMARIZE_MODEL} is not downloaded");
            return;
        }
        let mut server = Server::default();
        let call = |args: Value| json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"summarize","arguments":args}});
        let paragraph = "The Eiffel Tower is 324 metres tall, about the same height as an 81-storey building, and the tallest structure in Paris. Its base is square, measuring 125 metres on each side. During its construction, the Eiffel Tower surpassed the Washington Monument to become the tallest man-made structure in the world.";

        let r = ask(&mut server, call(json!({"text": paragraph}))).await;
        let text = r["result"]["content"][0]["text"].as_str().unwrap();
        assert!(r["result"]["isError"].is_null(), "{text}");
        assert!(
            text.contains("Eiffel") && !text.contains("split into"),
            "{text}"
        );

        // Thirty copies, about 2,000 tokens, as a file.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("long.md");
        std::fs::write(&file, vec![paragraph; 30].join("\n\n")).unwrap();
        let r = ask(&mut server, call(json!({"path": file}))).await;
        let text = r["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("split into 3 parts"), "{text}");
        assert!(text.contains("\n1. ") && text.contains("\n3. "), "{text}");

        for (args, error) in [
            (json!({}), "missing argument: text or path"),
            (json!({"text": "x", "path": "/tmp"}), "not both"),
            (json!({"path": dir.path()}), "is not a file"),
        ] {
            let r = ask(&mut server, call(args)).await;
            assert_eq!(r["result"]["isError"], true);
            let text = r["result"]["content"][0]["text"].as_str().unwrap();
            assert!(text.contains(error), "{text}");
        }
    }
}
