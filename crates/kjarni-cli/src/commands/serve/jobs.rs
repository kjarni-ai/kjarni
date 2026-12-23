//! `/v1/audio/jobs`: transcription that does not hold the request open.
//!
//! `POST /v1/audio/jobs` takes the form `/v1/audio/transcriptions` takes and
//! answers at once with a job id. `GET /v1/audio/jobs/{id}` gives the job's
//! status, its progress while it runs and, once it is done, the transcript in
//! any `response_format`. `DELETE` cancels a job, or removes a finished one.
//!
//! Jobs start in the order they were sent, `--jobs` of them at once. They are
//! kept in memory, so a restart drops them. The uploaded audio is deleted
//! when its job ends, and a finished job's result after `--job-ttl`.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Multipart, Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use kjarni::transcriber::{
    Task, TranscribeControl, TranscriptionProgress, TranscriptionResult, TranscriptionStage,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{Semaphore, mpsc};

use super::AppState;
use super::audio::{Format, audio_file, audio_format, prepare, read_upload, rendered};
use super::error::ApiError;
use super::models::resolve;

/// A job's work: given its progress and cancel hooks, the transcript.
pub type Work = Box<
    dyn FnOnce(
            TranscribeControl,
        )
            -> Pin<Box<dyn Future<Output = Result<TranscriptionResult, ApiError>> + Send>>
        + Send,
>;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Status {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl Status {
    fn name(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    fn finished(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

/// What a job was asked for.
pub struct JobSettings {
    pub model: String,
    pub task: Task,
    pub format: Format,
    pub words: bool,
    pub webhook_url: Option<String>,
}

struct Job {
    /// Its place in the order jobs were sent.
    seq: u64,
    settings: JobSettings,
    status: Status,
    created_at: u64,
    started_at: Option<u64>,
    finished_at: Option<u64>,
    /// When it finished, for `--job-ttl`.
    finished: Option<Instant>,
    progress: Option<TranscriptionProgress>,
    cancel: Arc<AtomicBool>,
    result: Option<Arc<TranscriptionResult>>,
    error: Option<String>,
}

struct Queued {
    id: String,
    work: Work,
}

/// The server's transcription jobs.
pub struct Jobs {
    jobs: Mutex<HashMap<String, Job>>,
    next_seq: Mutex<u64>,
    at_once: usize,
    keep: Duration,
    /// Started on the first job, so the server needs no runtime to build.
    queue: OnceLock<mpsc::UnboundedSender<Queued>>,
    me: Weak<Jobs>,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

fn new_id() -> String {
    let mut bytes = [0u8; 12];
    getrandom::fill(&mut bytes).expect("the system's random source");
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("job_{hex}")
}

fn stage_name(stage: &TranscriptionStage) -> &'static str {
    match stage {
        TranscriptionStage::LoadingAudio => "loading_audio",
        TranscriptionStage::Encoding => "encoding",
        TranscriptionStage::Decoding => "decoding",
        TranscriptionStage::Stitching => "stitching",
        TranscriptionStage::Diarizing => "diarizing",
    }
}

impl Jobs {
    /// `at_once` jobs run at a time; a finished job is kept for `keep`.
    pub fn new(at_once: usize, keep: Duration) -> Arc<Self> {
        Arc::new_cyclic(|me| Self {
            jobs: Mutex::new(HashMap::new()),
            next_seq: Mutex::new(0),
            at_once: at_once.max(1),
            keep,
            queue: OnceLock::new(),
            me: me.clone(),
        })
    }

    /// Queues `work` and returns the new job's status.
    pub fn submit(&self, settings: JobSettings, work: Work) -> Value {
        self.purge();
        let id = new_id();
        let seq = {
            let mut next = self.next_seq.lock().unwrap();
            *next += 1;
            *next
        };
        let job = Job {
            seq,
            settings,
            status: Status::Queued,
            created_at: now(),
            started_at: None,
            finished_at: None,
            finished: None,
            progress: None,
            cancel: Arc::new(AtomicBool::new(false)),
            result: None,
            error: None,
        };
        let status = {
            let mut jobs = self.jobs.lock().unwrap();
            jobs.insert(id.clone(), job);
            describe(&jobs, &id, None)
        };
        let queue = self.queue.get_or_init(|| self.start());
        // The dispatcher stops only once every sender is gone.
        let _ = queue.send(Queued { id, work });
        status
    }

    /// The job's status, with its result in `format` (by default the one it
    /// was sent with) once it is done.
    pub fn status(&self, id: &str, format: Option<Format>) -> Option<Value> {
        self.purge();
        let jobs = self.jobs.lock().unwrap();
        jobs.contains_key(id).then(|| describe(&jobs, id, format))
    }

    /// Every job's status, without results, oldest first.
    pub fn list(&self) -> Value {
        self.purge();
        let jobs = self.jobs.lock().unwrap();
        let mut ids: Vec<&String> = jobs.keys().collect();
        ids.sort_by_key(|id| jobs[*id].seq);
        let data: Vec<Value> = ids
            .into_iter()
            .map(|id| {
                let mut v = describe(&jobs, id, None);
                if let Some(o) = v.as_object_mut() {
                    o.remove("result");
                }
                v
            })
            .collect();
        json!({ "object": "list", "data": data })
    }

    /// Cancels a queued or running job, or removes a finished one.
    pub fn delete(&self, id: &str) -> Option<Value> {
        self.purge();
        let mut jobs = self.jobs.lock().unwrap();
        let status = jobs.get(id)?.status;
        if status.finished() {
            jobs.remove(id);
            return Some(json!({ "id": id, "object": "audio.job", "deleted": true }));
        }
        let job = jobs.get_mut(id)?;
        job.cancel.store(true, Ordering::Relaxed);
        if status == Status::Queued {
            // Never started: its audio goes when the dispatcher drops its work.
            job.status = Status::Cancelled;
            job.finished_at = Some(now());
            job.finished = Some(Instant::now());
            let body = describe(&jobs, id, None);
            if let Some(url) = jobs[id].settings.webhook_url.clone() {
                notify(url, body.clone());
            }
            return Some(body);
        }
        Some(describe(&jobs, id, None))
    }

    /// Drops finished jobs older than `keep`.
    fn purge(&self) {
        let keep = self.keep;
        self.jobs
            .lock()
            .unwrap()
            .retain(|_, job| job.finished.is_none_or(|at| at.elapsed() < keep));
    }

    /// Starts the dispatcher, which starts jobs in the order sent, and the
    /// sweeper, which drops old results.
    fn start(&self) -> mpsc::UnboundedSender<Queued> {
        let (send, receive) = mpsc::unbounded_channel();
        tokio::spawn(dispatch(self.me.clone(), self.at_once, receive));
        let me = self.me.clone();
        let every = self
            .keep
            .clamp(Duration::from_secs(1), Duration::from_secs(60));
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(every);
            loop {
                tick.tick().await;
                match me.upgrade() {
                    Some(jobs) => jobs.purge(),
                    None => break,
                }
            }
        });
        send
    }

    /// Marks a queued job running and gives its cancel flag, or `None` if it
    /// was cancelled or removed while it waited.
    fn begin(&self, id: &str) -> Option<Arc<AtomicBool>> {
        let mut jobs = self.jobs.lock().unwrap();
        let job = jobs.get_mut(id)?;
        if job.status != Status::Queued {
            return None;
        }
        job.status = Status::Running;
        job.started_at = Some(now());
        Some(job.cancel.clone())
    }

    fn progress(&self, id: &str, progress: &TranscriptionProgress) {
        if let Some(job) = self.jobs.lock().unwrap().get_mut(id) {
            job.progress = Some(progress.clone());
        }
    }

    /// Records how a job ended and returns its webhook and final status.
    fn end(
        &self,
        id: &str,
        outcome: Result<TranscriptionResult, ApiError>,
    ) -> Option<(String, Value)> {
        let mut jobs = self.jobs.lock().unwrap();
        let job = jobs.get_mut(id)?;
        let cancelled = job.cancel.load(Ordering::Relaxed);
        match outcome {
            Ok(result) => {
                job.status = Status::Completed;
                job.result = Some(Arc::new(result));
            }
            Err(_) if cancelled => job.status = Status::Cancelled,
            Err(e) => {
                job.status = Status::Failed;
                job.error = Some(e.message);
            }
        }
        job.progress = None;
        job.finished_at = Some(now());
        job.finished = Some(Instant::now());
        let url = job.settings.webhook_url.clone()?;
        Some((url, describe(&jobs, id, None)))
    }
}

async fn dispatch(jobs: Weak<Jobs>, at_once: usize, mut queue: mpsc::UnboundedReceiver<Queued>) {
    let slots = Arc::new(Semaphore::new(at_once));
    while let Some(Queued { id, work }) = queue.recv().await {
        let Ok(slot) = slots.clone().acquire_owned().await else {
            break;
        };
        let Some(this) = jobs.upgrade() else { break };
        let Some(cancel) = this.begin(&id) else {
            continue;
        };
        tokio::spawn(async move {
            let control = TranscribeControl {
                on_progress: Some(Arc::new({
                    let (jobs, id) = (Arc::downgrade(&this), id.clone());
                    move |p: &TranscriptionProgress, _: Option<&str>| {
                        if let Some(jobs) = jobs.upgrade() {
                            jobs.progress(&id, p);
                        }
                    }
                })),
                cancel: Some(cancel),
            };
            let outcome = work(control).await;
            drop(slot);
            if let Some((url, body)) = this.end(&id, outcome) {
                notify(url, body);
            }
        });
    }
}

/// POSTs a finished job's status to its webhook. A failure is logged; the
/// job's status is still there to poll.
fn notify(url: String, body: Value) {
    tokio::spawn(async move {
        let sent = async {
            reqwest::Client::builder()
                .timeout(Duration::from_secs(15))
                .build()?
                .post(&url)
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body.to_string())
                .send()
                .await?
                .error_for_status()
        };
        if let Err(e) = sent.await {
            eprintln!("job webhook {url} failed: {e}");
        }
    });
}

/// The status of job `id`, which must be in `jobs`.
fn describe(jobs: &HashMap<String, Job>, id: &str, format: Option<Format>) -> Value {
    let job = &jobs[id];
    let s = &job.settings;
    let format = format.unwrap_or(s.format);
    let mut body = json!({
        "id": id,
        "object": "audio.job",
        "status": job.status.name(),
        "model": s.model,
        "task": s.task.to_string(),
        "response_format": format_name(format),
        "created_at": job.created_at,
    });
    if let Some(at) = job.started_at {
        body["started_at"] = json!(at);
    }
    if let Some(at) = job.finished_at {
        body["finished_at"] = json!(at);
    }
    if job.status == Status::Queued {
        let ahead = jobs
            .values()
            .filter(|j| j.status == Status::Queued && j.seq < job.seq)
            .count();
        body["queue_position"] = json!(ahead);
    }
    if let Some(p) = &job.progress {
        let mut progress = json!({ "stage": stage_name(&p.stage), "current": p.current });
        if let Some(total) = p.total {
            progress["total"] = json!(total);
        }
        body["progress"] = progress;
    }
    if let Some(e) = &job.error {
        body["error"] = json!({ "message": e });
    }
    if let Some(result) = &job.result {
        body["result"] = rendered(result, format, s.task, s.words).into_value();
    }
    body
}

fn format_name(format: Format) -> &'static str {
    match format {
        Format::Json => "json",
        Format::Text => "text",
        Format::VerboseJson => "verbose_json",
        Format::Srt => "srt",
        Format::Vtt => "vtt",
    }
}

fn not_found(id: &str) -> ApiError {
    ApiError {
        status: StatusCode::NOT_FOUND,
        code: Some("not_found"),
        ..ApiError::bad_request(format!(
            "no job '{id}': it never existed, was deleted, or finished longer ago than the server keeps results"
        ))
    }
}

/// Whether `url` is an http or https address.
fn check_webhook(url: &str) -> Result<(), ApiError> {
    match reqwest::Url::parse(url) {
        Ok(u) if matches!(u.scheme(), "http" | "https") && u.host_str().is_some() => Ok(()),
        _ => Err(ApiError::invalid(
            "webhook_url",
            format!("webhook_url must be an http or https address, not '{url}'"),
        )),
    }
}

/// `POST /v1/audio/jobs`.
pub async fn create(
    State(app): State<Arc<AppState>>,
    form: Multipart,
) -> Result<Response, ApiError> {
    let mut upload = read_upload(form).await?;
    let extension = audio_format(upload.file_name.as_deref(), &upload.bytes)?;
    let model = resolve(upload.model.as_deref(), &app.models.defaults.transcribe)?;
    if let Some(url) = &upload.webhook_url {
        check_webhook(url)?;
    }
    let task = upload.task.unwrap_or(Task::Transcribe);
    // On disk while it waits, not in memory.
    let bytes = std::mem::take(&mut upload.bytes);
    let audio = tokio::task::spawn_blocking(move || audio_file(&bytes, extension))
        .await
        .map_err(ApiError::internal)??;
    let settings = JobSettings {
        model,
        task,
        format: upload.format,
        words: upload.words,
        webhook_url: upload.webhook_url.clone(),
    };
    let state = app.clone();
    let work: Work = Box::new(move |control| {
        Box::pin(async move {
            // Timed, so the result can be given in every format.
            let prepared = prepare(&state, &upload, task, true).await?;
            tokio::task::spawn_blocking(move || {
                let result = prepared.transcribe(audio.path(), &control);
                drop(audio);
                result
            })
            .await
            .map_err(ApiError::internal)?
        })
    });
    let status = app.jobs.submit(settings, work);
    Ok((StatusCode::ACCEPTED, Json(status)).into_response())
}

#[derive(Deserialize)]
pub struct JobQuery {
    response_format: Option<String>,
}

/// `GET /v1/audio/jobs/{id}`.
pub async fn get(
    State(app): State<Arc<AppState>>,
    Path(id): Path<String>,
    Query(query): Query<JobQuery>,
) -> Result<Json<Value>, ApiError> {
    let format = query
        .response_format
        .as_deref()
        .map(|f| Format::parse(f.trim()))
        .transpose()?;
    app.jobs
        .status(&id, format)
        .map(Json)
        .ok_or_else(|| not_found(&id))
}

/// `GET /v1/audio/jobs`.
pub async fn list(State(app): State<Arc<AppState>>) -> Json<Value> {
    Json(app.jobs.list())
}

/// `DELETE /v1/audio/jobs/{id}`.
pub async fn delete(
    State(app): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    app.jobs.delete(&id).map(Json).ok_or_else(|| not_found(&id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kjarni::transcriber::TranscriptionSegment;
    use tokio::sync::oneshot;

    fn transcript() -> TranscriptionResult {
        TranscriptionResult {
            text: " Ask not.".into(),
            segments: vec![TranscriptionSegment {
                start: 0.5,
                end: 1.25,
                text: " Ask not.".into(),
                ..Default::default()
            }],
            language: "en".into(),
            duration_secs: 2.0,
            voices: Vec::new(),
        }
    }

    fn settings(format: Format) -> JobSettings {
        JobSettings {
            model: "whisper-small".into(),
            task: Task::Transcribe,
            format,
            words: false,
            webhook_url: None,
        }
    }

    /// Work that records when it starts, then waits for `go`.
    fn gated(
        n: usize,
        started: Arc<Mutex<Vec<usize>>>,
        go: oneshot::Receiver<Result<(), String>>,
    ) -> Work {
        Box::new(move |_| {
            Box::pin(async move {
                started.lock().unwrap().push(n);
                match go.await {
                    Ok(Ok(())) => Ok(transcript()),
                    Ok(Err(e)) => Err(ApiError::bad_request(e)),
                    Err(_) => Err(ApiError::bad_request("dropped")),
                }
            })
        })
    }

    fn id(status: &Value) -> String {
        status["id"].as_str().unwrap().to_string()
    }

    /// Polls until job `id` has `status`.
    async fn until(jobs: &Jobs, id: &str, status: &str) -> Value {
        for _ in 0..500 {
            let now = jobs.status(id, None).expect("the job");
            if now["status"] == status {
                return now;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!(
            "job {id} never became {status}: {:?}",
            jobs.status(id, None)
        );
    }

    #[tokio::test]
    async fn jobs_start_in_the_order_sent_one_at_a_time() {
        let jobs = Jobs::new(1, Duration::from_secs(60));
        let started = Arc::new(Mutex::new(Vec::new()));
        let (mut gos, mut ids) = (Vec::new(), Vec::new());
        for n in 0..3 {
            let (go, wait) = oneshot::channel();
            gos.push(go);
            let status = jobs.submit(settings(Format::Json), gated(n, started.clone(), wait));
            assert_eq!(status["status"], "queued");
            assert!(id(&status).starts_with("job_"));
            ids.push(id(&status));
        }
        until(&jobs, &ids[0], "running").await;
        assert_eq!(jobs.status(&ids[1], None).unwrap()["queue_position"], 0);
        assert_eq!(jobs.status(&ids[2], None).unwrap()["queue_position"], 1);
        assert_eq!(*started.lock().unwrap(), [0]);

        for (n, go) in gos.into_iter().enumerate() {
            go.send(Ok(())).unwrap();
            let done = until(&jobs, &ids[n], "completed").await;
            assert_eq!(done["result"], json!({ "text": "Ask not." }));
            assert!(done["finished_at"].as_u64().unwrap() >= done["created_at"].as_u64().unwrap());
        }
        assert_eq!(*started.lock().unwrap(), [0, 1, 2]);
        let list = jobs.list();
        let listed: Vec<&str> = list["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|j| j["id"].as_str().unwrap())
            .collect();
        assert_eq!(listed, ids);
        assert!(list["data"][0].get("result").is_none());
    }

    #[tokio::test]
    async fn two_slots_run_two_jobs_at_once() {
        let jobs = Jobs::new(2, Duration::from_secs(60));
        let started = Arc::new(Mutex::new(Vec::new()));
        let mut gos = Vec::new();
        let mut ids = Vec::new();
        for n in 0..3 {
            let (go, wait) = oneshot::channel();
            gos.push(go);
            ids.push(id(
                &jobs.submit(settings(Format::Json), gated(n, started.clone(), wait))
            ));
        }
        until(&jobs, &ids[0], "running").await;
        until(&jobs, &ids[1], "running").await;
        assert_eq!(jobs.status(&ids[2], None).unwrap()["status"], "queued");
        for go in gos {
            go.send(Ok(())).unwrap();
        }
        until(&jobs, &ids[2], "completed").await;
    }

    #[tokio::test]
    async fn a_result_comes_in_any_format() {
        let jobs = Jobs::new(1, Duration::from_secs(60));
        let (go, wait) = oneshot::channel();
        let job = id(&jobs.submit(settings(Format::Srt), gated(0, Default::default(), wait)));
        go.send(Ok(())).unwrap();
        let done = until(&jobs, &job, "completed").await;
        assert_eq!(done["response_format"], "srt");
        assert_eq!(
            done["result"],
            "1\n00:00:00,500 --> 00:00:01,250\nAsk not.\n\n"
        );
        let vtt = jobs.status(&job, Some(Format::Vtt)).unwrap();
        assert!(
            vtt["result"]
                .as_str()
                .unwrap()
                .starts_with("WEBVTT\n\n00:00:00.500 --> 00:00:01.250\nAsk not.")
        );
        let verbose = jobs.status(&job, Some(Format::VerboseJson)).unwrap();
        assert_eq!(verbose["result"]["segments"][0]["start"], 0.5);
        assert_eq!(verbose["result"]["language"], "en");
    }

    #[tokio::test]
    async fn a_failed_job_says_why() {
        let jobs = Jobs::new(1, Duration::from_secs(60));
        let (go, wait) = oneshot::channel();
        let job = id(&jobs.submit(settings(Format::Json), gated(0, Default::default(), wait)));
        go.send(Err("could not transcribe the audio: no samples".into()))
            .unwrap();
        let failed = until(&jobs, &job, "failed").await;
        assert_eq!(
            failed["error"]["message"],
            "could not transcribe the audio: no samples"
        );
        assert!(failed.get("result").is_none());
    }

    #[tokio::test]
    async fn progress_shows_while_a_job_runs() {
        let jobs = Jobs::new(1, Duration::from_secs(60));
        let (go, wait) = oneshot::channel::<()>();
        let work: Work = Box::new(move |control| {
            Box::pin(async move {
                let report = control.on_progress.as_ref().unwrap();
                report(
                    &TranscriptionProgress::new(TranscriptionStage::Decoding, 3, Some(12)),
                    None,
                );
                let _ = wait.await;
                Ok(transcript())
            })
        });
        let job = id(&jobs.submit(settings(Format::Json), work));
        let mut seen = Value::Null;
        for _ in 0..500 {
            seen = jobs.status(&job, None).unwrap();
            if seen.get("progress").is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            seen["progress"],
            json!({ "stage": "decoding", "current": 3, "total": 12 })
        );
        go.send(()).unwrap();
        let done = until(&jobs, &job, "completed").await;
        assert!(done.get("progress").is_none());
    }

    #[tokio::test]
    async fn the_audio_goes_when_a_job_ends_or_is_cancelled_before_it_starts() {
        let jobs = Jobs::new(1, Duration::from_secs(60));
        let with_file = |go: oneshot::Receiver<()>| {
            let file = tempfile::NamedTempFile::new().unwrap();
            let path = file.path().to_path_buf();
            let work: Work = Box::new(move |_| {
                Box::pin(async move {
                    let _ = go.await;
                    drop(file);
                    Ok(transcript())
                })
            });
            (path, work)
        };
        let (go_first, wait) = oneshot::channel();
        let (first_path, work) = with_file(wait);
        let first = id(&jobs.submit(settings(Format::Json), work));
        let (_go_second, wait) = oneshot::channel();
        let (second_path, work) = with_file(wait);
        let second = id(&jobs.submit(settings(Format::Json), work));
        until(&jobs, &first, "running").await;
        assert!(first_path.exists() && second_path.exists());

        // Cancelled while it waits: it never runs, and its file goes when
        // its turn comes.
        assert_eq!(jobs.delete(&second).unwrap()["status"], "cancelled");
        go_first.send(()).unwrap();
        until(&jobs, &first, "completed").await;
        assert!(!first_path.exists());
        for _ in 0..500 {
            if !second_path.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!second_path.exists());
        assert_eq!(jobs.status(&second, None).unwrap()["status"], "cancelled");

        // A finished job is removed.
        assert_eq!(jobs.delete(&first).unwrap()["deleted"], true);
        assert!(jobs.status(&first, None).is_none());
    }

    #[tokio::test]
    async fn a_running_job_is_cancelled_at_its_next_check() {
        let jobs = Jobs::new(1, Duration::from_secs(60));
        let work: Work = Box::new(move |control| {
            Box::pin(async move {
                while !control.is_cancelled() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                Err(ApiError::bad_request("cancelled"))
            })
        });
        let job = id(&jobs.submit(settings(Format::Json), work));
        until(&jobs, &job, "running").await;
        assert_eq!(jobs.delete(&job).unwrap()["status"], "running");
        let cancelled = until(&jobs, &job, "cancelled").await;
        assert!(cancelled.get("error").is_none());
    }

    #[tokio::test]
    async fn results_are_dropped_after_their_time() {
        let jobs = Jobs::new(1, Duration::from_millis(200));
        let (go, wait) = oneshot::channel();
        let job = id(&jobs.submit(settings(Format::Json), gated(0, Default::default(), wait)));
        go.send(Ok(())).unwrap();
        until(&jobs, &job, "completed").await;
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert!(jobs.status(&job, None).is_none());
        assert_eq!(jobs.list()["data"], json!([]));
    }

    #[tokio::test]
    async fn the_webhook_gets_the_finished_job() {
        use axum::routing::post;
        let (tell, heard) = oneshot::channel::<Value>();
        let tell = Arc::new(Mutex::new(Some(tell)));
        let hook = axum::Router::new().route(
            "/done",
            post(move |Json(body): Json<Value>| async move {
                if let Some(tell) = tell.lock().unwrap().take() {
                    let _ = tell.send(body);
                }
                StatusCode::NO_CONTENT
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, hook).await });

        let jobs = Jobs::new(1, Duration::from_secs(60));
        let (go, wait) = oneshot::channel();
        let job = id(&jobs.submit(
            JobSettings {
                webhook_url: Some(format!("http://{address}/done")),
                ..settings(Format::Text)
            },
            gated(0, Default::default(), wait),
        ));
        go.send(Ok(())).unwrap();
        let body = tokio::time::timeout(Duration::from_secs(10), heard)
            .await
            .expect("the webhook is called")
            .unwrap();
        assert_eq!(body["id"], job);
        assert_eq!(body["status"], "completed");
        assert_eq!(body["result"], "Ask not.\n");
    }

    #[test]
    fn a_webhook_must_be_http() {
        assert!(check_webhook("https://example.com/hook").is_ok());
        assert!(check_webhook("http://127.0.0.1:9000/done").is_ok());
        for bad in ["ftp://example.com/x", "not a url", "file:///etc/passwd"] {
            let e = check_webhook(bad).unwrap_err();
            assert_eq!(e.param, Some("webhook_url"), "{bad}");
        }
    }
}
