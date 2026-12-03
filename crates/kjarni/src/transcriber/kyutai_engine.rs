//! Kyutai jobs sharing one loaded model. Every live session and every file
//! has a stream of its own; one thread steps all the streams with audio
//! waiting together, so the model's weights are read once for all of them.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};

use anyhow::{Result, anyhow};
use kjarni_models::models::kyutai_stt::{KyutaiModel, KyutaiStream, KyutaiWord};

/// The most audio, in 24 kHz samples, a stream is stepped through in one
/// round: two frames, so a long file never holds up a live session for
/// longer than that.
const ROUND: usize = 3_840;

/// A shared Kyutai model and the thread that steps its streams.
pub(crate) struct KyutaiEngine {
    model: KyutaiModel,
    /// `None` once the engine is being dropped.
    jobs: Mutex<Option<Sender<Job>>>,
    stepper: Option<std::thread::JoinHandle<()>>,
    slots: Arc<Slots>,
}

/// One job's audio for the stepping thread.
struct Job {
    stream: KyutaiStream,
    pcm: Vec<f32>,
    /// Feed the model's closing silence after the audio and end the last
    /// word.
    finish: bool,
    reply: Sender<(KyutaiStream, Result<Vec<KyutaiWord>>)>,
}

impl KyutaiEngine {
    /// `max_streams` limits how many streams are open at once; `None` for
    /// no limit, as on the CPU.
    pub(crate) fn new(model: KyutaiModel, max_streams: Option<usize>) -> Self {
        let (jobs, rx) = channel();
        let stepper = model.clone();
        let stepper = std::thread::Builder::new()
            .name("kyutai-streams".into())
            .spawn(move || step_jobs(&stepper, rx))
            .expect("start the Kyutai stepping thread");
        Self {
            model,
            jobs: Mutex::new(Some(jobs)),
            stepper: Some(stepper),
            slots: Arc::new(Slots {
                limit: max_streams,
                open: Mutex::new(0),
                freed: Condvar::new(),
            }),
        }
    }

    pub(crate) fn languages(&self) -> &[String] {
        self.model.languages()
    }

    /// A new stream. When every stream is in use, `wait` waits for one to
    /// close; otherwise it is an error.
    pub(crate) fn session(self: &Arc<Self>, wait: bool) -> Result<KyutaiSession> {
        let slot = self.slots.take(wait)?;
        let stream = self.model.stream()?;
        Ok(KyutaiSession {
            stream: Some(stream),
            engine: self.clone(),
            _slot: slot,
        })
    }
}

impl Drop for KyutaiEngine {
    /// Ends the stepping thread and waits for it, so the model's GPU
    /// resources are freed before the engine is gone.
    fn drop(&mut self) {
        self.jobs.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(stepper) = self.stepper.take() {
            let _ = stepper.join();
        }
    }
}

/// One stream on a [`KyutaiEngine`].
pub(crate) struct KyutaiSession {
    /// Dropped before the slot, so its room on the GPU is free when the slot
    /// is.
    stream: Option<KyutaiStream>,
    engine: Arc<KyutaiEngine>,
    _slot: SlotGuard,
}

impl KyutaiSession {
    /// Adds 24 kHz samples and returns the words they complete.
    pub(crate) fn push(&mut self, pcm: Vec<f32>) -> Result<Vec<KyutaiWord>> {
        self.run(pcm, false)
    }

    /// Adds the last samples, then the closing silence, and returns the
    /// remaining words.
    pub(crate) fn finish(&mut self, pcm: Vec<f32>) -> Result<Vec<KyutaiWord>> {
        self.run(pcm, true)
    }

    fn run(&mut self, pcm: Vec<f32>, finish: bool) -> Result<Vec<KyutaiWord>> {
        let stream = self
            .stream
            .take()
            .ok_or_else(|| anyhow!("this stream failed earlier; start a new one"))?;
        let (reply, answer) = channel();
        let stopped = || anyhow!("the Kyutai stepping thread stopped");
        self.engine
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .ok_or_else(stopped)?
            .send(Job {
                stream,
                pcm,
                finish,
                reply,
            })
            .map_err(|_| stopped())?;
        let (stream, words) = answer.recv().map_err(|_| stopped())?;
        self.stream = Some(stream);
        words
    }
}

/// A job being stepped: how far through its audio and closing silence.
struct Running {
    job: Job,
    at: usize,
    silence: usize,
    words: Vec<KyutaiWord>,
}

impl Running {
    fn done(&self) -> bool {
        self.at == self.job.pcm.len() && self.silence == 0
    }
}

/// The stepping thread: waits for jobs, then steps every running job by up
/// to [`ROUND`] samples at a time, together, answering each when its audio
/// is used up. Ends when the engine is dropped.
fn step_jobs(model: &KyutaiModel, jobs: Receiver<Job>) {
    let silence = vec![0.0; ROUND];
    let mut running: Vec<Running> = Vec::new();
    let start = |job: Job| Running {
        silence: if job.finish { model.tail_samples() } else { 0 },
        job,
        at: 0,
        words: Vec::new(),
    };
    loop {
        if running.is_empty() {
            match jobs.recv() {
                Ok(job) => running.push(start(job)),
                Err(_) => return,
            }
        }
        running.extend(jobs.try_iter().map(start));

        let mut items: Vec<(&mut KyutaiStream, &[f32])> = Vec::with_capacity(running.len());
        let mut taken = Vec::with_capacity(running.len());
        for r in running.iter_mut() {
            let (n, from_silence) = if r.at < r.job.pcm.len() {
                ((r.job.pcm.len() - r.at).min(ROUND), false)
            } else {
                (r.silence.min(ROUND), true)
            };
            taken.push((n, from_silence));
            let piece = if from_silence {
                &silence[..n]
            } else {
                &r.job.pcm[r.at..r.at + n]
            };
            items.push((&mut r.job.stream, piece));
        }
        let stepped = model.push_batch(&mut items);
        drop(items);

        match stepped {
            Ok(words) => {
                for ((r, (n, from_silence)), words) in running.iter_mut().zip(taken).zip(words) {
                    if from_silence {
                        r.silence -= n;
                    } else {
                        r.at += n;
                    }
                    r.words.extend(words);
                }
                let mut i = 0;
                while i < running.len() {
                    if running[i].done() {
                        let mut r = running.swap_remove(i);
                        if r.job.finish {
                            r.words.extend(model.take_word(&mut r.job.stream));
                        }
                        let _ = r.job.reply.send((r.job.stream, Ok(r.words)));
                    } else {
                        i += 1;
                    }
                }
            }
            Err(e) => {
                // Every job in the round fails; each caller gets its stream
                // back, which the caller then drops.
                let message = format!("{e:#}");
                for r in running.drain(..) {
                    let _ = r
                        .job
                        .reply
                        .send((r.job.stream, Err(anyhow!(message.clone()))));
                }
            }
        }
    }
}

/// Counts the open streams against a limit.
struct Slots {
    limit: Option<usize>,
    open: Mutex<usize>,
    freed: Condvar,
}

impl Slots {
    fn take(self: &Arc<Self>, wait: bool) -> Result<SlotGuard> {
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(limit) = self.limit {
            while *open >= limit {
                if !wait {
                    return Err(anyhow!(
                        "all {limit} streams of this Kyutai model are in use; \
                         load it with room for more streams"
                    ));
                }
                open = self.freed.wait(open).unwrap_or_else(|e| e.into_inner());
            }
        }
        *open += 1;
        Ok(SlotGuard {
            slots: self.clone(),
        })
    }
}

struct SlotGuard {
    slots: Arc<Slots>,
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        *self.slots.open.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        self.slots.freed.notify_one();
    }
}
