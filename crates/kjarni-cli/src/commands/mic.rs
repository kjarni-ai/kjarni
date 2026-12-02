//! Mono audio from a microphone, delivered in pieces as it is recorded.
//!
//! On Linux, ALSA's library is loaded when a microphone is opened, so the
//! binary needs no audio libraries to build or start; PipeWire and
//! PulseAudio both serve ALSA's `default` device. On macOS and Windows,
//! `cpal` uses CoreAudio and WASAPI.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

use anyhow::{Result, anyhow};

/// An open microphone. Recording stops when it is dropped.
pub struct Microphone {
    pieces: Receiver<Vec<f32>>,
    captured: Arc<AtomicU64>,
    sample_rate: u32,
    name: String,
    _capture: platform::Capture,
}

impl Microphone {
    /// Opens `device`, or the system's default input.
    pub fn open(device: Option<&str>) -> Result<Self> {
        let (tx, pieces) = std::sync::mpsc::channel();
        let captured = Arc::new(AtomicU64::new(0));
        let counter = captured.clone();
        let send = move |piece: Vec<f32>| {
            counter.fetch_add(piece.len() as u64, Ordering::Relaxed);
            tx.send(piece).is_ok()
        };
        let (capture, sample_rate, name) = platform::open(device, Box::new(send))?;
        Ok(Self {
            pieces,
            captured,
            sample_rate,
            name,
            _capture: capture,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Seconds recorded so far.
    pub fn captured_secs(&self) -> f32 {
        (self.captured.load(Ordering::Relaxed) as f64 / self.sample_rate as f64) as f32
    }

    /// Everything recorded since the last call, waiting up to `timeout` for
    /// something; `None` if nothing came.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<Option<Vec<f32>>> {
        let mut samples = match self.pieces.recv_timeout(timeout) {
            Ok(piece) => piece,
            Err(RecvTimeoutError::Timeout) => return Ok(None),
            Err(RecvTimeoutError::Disconnected) => {
                return Err(anyhow!("the microphone stopped recording"));
            }
        };
        while let Ok(piece) = self.pieces.try_recv() {
            samples.extend(piece);
        }
        Ok(Some(samples))
    }
}

/// Takes each recorded piece; false once nobody is listening.
type Sink = Box<dyn FnMut(Vec<f32>) -> bool + Send>;

#[cfg(target_os = "linux")]
mod platform {
    use std::ffi::{CStr, CString, c_char, c_int, c_long, c_uint, c_ulong, c_void};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread::JoinHandle;

    use anyhow::{Result, anyhow};
    use libloading::Library;

    use super::Sink;

    const STREAM_CAPTURE: c_int = 1;
    const FORMAT_FLOAT_LE: c_int = 14;
    const ACCESS_RW_INTERLEAVED: c_int = 3;
    /// ALSA converts whatever the device records to this, mono.
    const RATE: c_uint = 24_000;
    const LATENCY_US: c_uint = 100_000;
    /// 20 ms a read.
    const FRAMES_PER_READ: usize = RATE as usize / 50;

    type Pcm = *mut c_void;

    struct Alsa {
        open: unsafe extern "C" fn(*mut Pcm, *const c_char, c_int, c_int) -> c_int,
        set_params: unsafe extern "C" fn(Pcm, c_int, c_int, c_uint, c_uint, c_int, c_uint) -> c_int,
        readi: unsafe extern "C" fn(Pcm, *mut c_void, c_ulong) -> c_long,
        recover: unsafe extern "C" fn(Pcm, c_int, c_int) -> c_int,
        close: unsafe extern "C" fn(Pcm) -> c_int,
        strerror: unsafe extern "C" fn(c_int) -> *const c_char,
        _lib: Library,
    }

    impl Alsa {
        fn load() -> Result<Self> {
            // SAFETY: libasound is a plain C library with no initialisers
            // that depend on the loading program.
            let lib = unsafe { Library::new("libasound.so.2") }.map_err(|e| {
                anyhow!(
                    "could not load ALSA (libasound.so.2), which the microphone needs: {e}. \
                     Install it with your package manager, e.g. libasound2 or alsa-lib."
                )
            })?;
            // SAFETY: each symbol is ALSA's own, with the C signature given
            // in alsa/pcm.h and alsa/error.h.
            unsafe {
                Ok(Self {
                    open: *lib.get(b"snd_pcm_open\0")?,
                    set_params: *lib.get(b"snd_pcm_set_params\0")?,
                    readi: *lib.get(b"snd_pcm_readi\0")?,
                    recover: *lib.get(b"snd_pcm_recover\0")?,
                    close: *lib.get(b"snd_pcm_close\0")?,
                    strerror: *lib.get(b"snd_strerror\0")?,
                    _lib: lib,
                })
            }
        }

        fn error(&self, code: c_int) -> String {
            // SAFETY: snd_strerror returns a static string for any code.
            unsafe { CStr::from_ptr((self.strerror)(code)) }
                .to_string_lossy()
                .into_owned()
        }
    }

    /// The capture thread; dropping it stops it.
    pub struct Capture {
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    impl Drop for Capture {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    pub fn open(device: Option<&str>, mut sink: Sink) -> Result<(Capture, u32, String)> {
        let name = device.unwrap_or("default").to_string();
        let c_name = CString::new(name.clone())?;
        let stop = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<()>>(1);
        let thread_stop = stop.clone();
        // The device is opened, read and closed on one thread.
        let thread = std::thread::spawn(move || {
            let alsa = match Alsa::load() {
                Ok(alsa) => alsa,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let mut pcm: Pcm = std::ptr::null_mut();
            // SAFETY: pcm receives a handle on success; c_name is a valid C string.
            let rc = unsafe { (alsa.open)(&mut pcm, c_name.as_ptr(), STREAM_CAPTURE, 0) };
            if rc < 0 {
                let _ = ready_tx.send(Err(anyhow!(
                    "could not open the microphone '{}': {}",
                    c_name.to_string_lossy(),
                    alsa.error(rc)
                )));
                return;
            }
            // SAFETY: pcm is the open handle; ALSA resamples and mixes to
            // the format asked for (soft_resample = 1).
            let rc = unsafe {
                (alsa.set_params)(
                    pcm,
                    FORMAT_FLOAT_LE,
                    ACCESS_RW_INTERLEAVED,
                    1,
                    RATE,
                    1,
                    LATENCY_US,
                )
            };
            if rc < 0 {
                let _ = ready_tx.send(Err(anyhow!(
                    "the microphone '{}' cannot record 24 kHz mono: {}. A 'plughw:' device converts for you.",
                    c_name.to_string_lossy(),
                    alsa.error(rc)
                )));
                // SAFETY: pcm is open and closed once.
                unsafe { (alsa.close)(pcm) };
                return;
            }
            let _ = ready_tx.send(Ok(()));
            let mut buffer = vec![0f32; FRAMES_PER_READ];
            while !thread_stop.load(Ordering::Relaxed) {
                // SAFETY: buffer holds FRAMES_PER_READ mono f32 frames.
                let n = unsafe {
                    (alsa.readi)(pcm, buffer.as_mut_ptr().cast(), FRAMES_PER_READ as c_ulong)
                };
                if n < 0 {
                    // An overrun or a suspend: recover and carry on.
                    // SAFETY: pcm is open; n is the error ALSA returned.
                    if unsafe { (alsa.recover)(pcm, n as c_int, 1) } < 0 {
                        eprintln!("\nThe microphone stopped: {}", alsa.error(n as c_int));
                        break;
                    }
                    continue;
                }
                if !sink(buffer[..n as usize].to_vec()) {
                    break;
                }
            }
            // SAFETY: pcm is open and closed once.
            unsafe { (alsa.close)(pcm) };
        });
        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let _ = thread.join();
                return Err(e);
            }
            Err(_) => {
                let _ = thread.join();
                return Err(anyhow!("the microphone thread stopped before opening"));
            }
        }
        let capture = Capture {
            stop,
            thread: Some(thread),
        };
        Ok((capture, RATE, name))
    }
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
mod platform {
    use anyhow::{Result, anyhow};
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{FromSample, Sample, SampleFormat, SizedSample};

    use super::Sink;

    /// The open stream; dropping it stops recording.
    pub struct Capture {
        _stream: cpal::Stream,
    }

    pub fn open(device: Option<&str>, sink: Sink) -> Result<(Capture, u32, String)> {
        let host = cpal::default_host();
        let device = match device {
            None => host
                .default_input_device()
                .ok_or_else(|| anyhow!("no microphone found"))?,
            Some(wanted) => {
                let wanted_lower = wanted.to_lowercase();
                host.input_devices()?
                    .find(|d| {
                        d.description()
                            .map(|desc| desc.name().to_lowercase().contains(&wanted_lower))
                            .unwrap_or(false)
                    })
                    .ok_or_else(|| anyhow!("no microphone named '{wanted}'"))?
            }
        };
        let name = device
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "the microphone".into());
        let supported = device.default_input_config()?;
        let channels = supported.channels() as usize;
        let rate = supported.sample_rate();
        let config = supported.config();
        let stream = match supported.sample_format() {
            SampleFormat::F32 => build::<f32>(&device, config, channels, sink)?,
            SampleFormat::I16 => build::<i16>(&device, config, channels, sink)?,
            SampleFormat::I32 => build::<i32>(&device, config, channels, sink)?,
            SampleFormat::U16 => build::<u16>(&device, config, channels, sink)?,
            other => {
                return Err(anyhow!(
                    "the microphone records {other}, which is not supported"
                ));
            }
        };
        stream.play()?;
        Ok((Capture { _stream: stream }, rate, name))
    }

    /// A stream that averages each frame's channels to mono.
    fn build<T>(
        device: &cpal::Device,
        config: cpal::StreamConfig,
        channels: usize,
        mut sink: Sink,
    ) -> Result<cpal::Stream>
    where
        T: SizedSample,
        f32: FromSample<T>,
    {
        let stream = device.build_input_stream::<T, _, _>(
            config,
            move |data: &[T], _| {
                let mono = data
                    .chunks(channels.max(1))
                    .map(|frame| {
                        frame.iter().map(|&s| f32::from_sample(s)).sum::<f32>() / frame.len() as f32
                    })
                    .collect();
                sink(mono);
            },
            |e| eprintln!("\nMicrophone error: {e}"),
            None,
        )?;
        Ok(stream)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
mod platform {
    use anyhow::{Result, anyhow};

    use super::Sink;

    pub struct Capture;

    pub fn open(_device: Option<&str>, _sink: Sink) -> Result<(Capture, u32, String)> {
        Err(anyhow!(
            "the microphone is supported on Linux, macOS and Windows"
        ))
    }
}
