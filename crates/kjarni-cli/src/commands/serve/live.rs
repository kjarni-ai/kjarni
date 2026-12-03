//! `/v1/audio/live`: speech to text over a WebSocket, each word sent as soon
//! as it is heard.
//!
//! The client sends binary messages of mono samples, at the `sample_rate` and
//! `encoding` of the URL's query, any number at a time. The server answers
//! each word as `{"type":"word","text":"...","start":0.56}`, `start` in
//! seconds from the start of the audio. To end, the client sends
//! `{"type":"finish"}`; the server sends the remaining words, then
//! `{"type":"done","duration":12.5}`, and closes. Any failure is sent as
//! `{"type":"error","message":"..."}` before the server closes.

use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::Response;
use kjarni::transcriber::{LiveTranscription, LiveWord};
use serde::Deserialize;
use serde_json::json;

use super::AppState;
use super::error::ApiError;
use super::models::resolve;

/// The streaming model a request naming none gets.
pub const DEFAULT_LIVE_MODEL: &str = "kyutai-stt-1b-en-fr";

#[derive(Debug, Deserialize)]
pub struct LiveQuery {
    model: Option<String>,
    sample_rate: Option<u32>,
    encoding: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Encoding {
    /// 16-bit signed little-endian integers.
    S16,
    /// 32-bit little-endian floats.
    F32,
}

impl Encoding {
    fn parse(name: Option<&str>) -> Result<Self, ApiError> {
        match name.unwrap_or("pcm_s16le") {
            "pcm_s16le" => Ok(Self::S16),
            "pcm_f32le" => Ok(Self::F32),
            other => Err(ApiError::invalid(
                "encoding",
                format!("encoding must be pcm_s16le or pcm_f32le, not '{other}'"),
            )),
        }
    }

    /// The samples in `bytes`, or `None` if they are not a whole number of
    /// samples.
    fn decode(self, bytes: &[u8]) -> Option<Vec<f32>> {
        match self {
            Self::S16 if bytes.len().is_multiple_of(2) => Some(
                bytes
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32_768.0)
                    .collect(),
            ),
            Self::F32 if bytes.len().is_multiple_of(4) => Some(
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
            ),
            _ => None,
        }
    }
}

pub async fn live(
    State(state): State<Arc<AppState>>,
    Query(query): Query<LiveQuery>,
    upgrade: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    let name = resolve(query.model.as_deref(), DEFAULT_LIVE_MODEL)?;
    let encoding = Encoding::parse(query.encoding.as_deref())?;
    let rate = query.sample_rate.unwrap_or(16_000);
    if !(8_000..=192_000).contains(&rate) {
        return Err(ApiError::invalid(
            "sample_rate",
            format!("sample_rate must be from 8000 to 192000, not {rate}"),
        ));
    }
    let transcriber = state.models.transcriber(&name).await?;
    // Started before the upgrade, so a model that can't stream, or one with
    // every stream in use, is an HTTP error the client can read.
    let session = transcriber.live(rate).map_err(|e| {
        let message = e.to_string();
        if message.contains("in use") {
            ApiError {
                status: StatusCode::SERVICE_UNAVAILABLE,
                code: Some("streams_in_use"),
                ..ApiError::bad_request(message)
            }
        } else {
            ApiError::invalid("model", message)
        }
    })?;
    Ok(upgrade.on_upgrade(move |socket| serve(socket, session, encoding)))
}

async fn serve(mut socket: WebSocket, mut session: LiveTranscription, encoding: Encoding) {
    while let Some(message) = socket.recv().await {
        let message = match message {
            Ok(m) => m,
            Err(_) => return,
        };
        match message {
            Message::Binary(bytes) => {
                let Some(samples) = encoding.decode(&bytes) else {
                    let _ = fail(&mut socket, "a message is not a whole number of samples").await;
                    return;
                };
                let words = tokio::task::block_in_place(|| session.push(&samples));
                match words {
                    Ok(words) => {
                        if send_words(&mut socket, words).await.is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = fail(&mut socket, &e.to_string()).await;
                        return;
                    }
                }
            }
            Message::Text(text) => {
                let finish = serde_json::from_str::<serde_json::Value>(&text)
                    .ok()
                    .and_then(|v| v.get("type").and_then(|t| t.as_str()).map(str::to_owned));
                if finish.as_deref() != Some("finish") {
                    let _ = fail(&mut socket, "text messages must be {\"type\":\"finish\"}").await;
                    return;
                }
                let duration = session.duration_secs();
                let words = tokio::task::block_in_place(|| session.finish());
                match words {
                    Ok(words) => {
                        if send_words(&mut socket, words).await.is_ok() {
                            let done = json!({ "type": "done", "duration": duration });
                            let _ = socket.send(Message::Text(done.to_string().into())).await;
                        }
                    }
                    Err(e) => {
                        let _ = fail(&mut socket, &e.to_string()).await;
                    }
                }
                let _ = socket.send(Message::Close(None)).await;
                return;
            }
            Message::Close(_) => return,
            Message::Ping(_) | Message::Pong(_) => {}
        }
    }
}

async fn send_words(socket: &mut WebSocket, words: Vec<LiveWord>) -> Result<(), axum::Error> {
    for word in words {
        let message = json!({ "type": "word", "text": word.text, "start": word.start });
        socket
            .send(Message::Text(message.to_string().into()))
            .await?;
    }
    Ok(())
}

async fn fail(socket: &mut WebSocket, message: &str) -> Result<(), axum::Error> {
    let error = json!({ "type": "error", "message": message });
    socket.send(Message::Text(error.to_string().into())).await?;
    socket.send(Message::Close(None)).await
}
