//! Which notes are played (Basic Pitch) over the C ABI.
//!
//! A transcriber handle owns the loaded model (155 KB). A recording comes back
//! as notes in seconds, each with a MIDI number, a loudness and its pitch
//! bends, and can be written as a MIDI file. The raw frames (note activity,
//! onsets and pitch contour) come from a recording or a live stream.

use crate::error::set_last_error;
use crate::transcriber::error_code;
use crate::{KjarniErrorCode, get_runtime};
use kjarni::notes::{Note, NoteFrames, NoteStream, NoteTranscriber, NoteTranscription};
use kjarni::transcriber::TranscriberError;
use std::ffi::{CStr, c_char};
use std::ptr;

/// Configuration for a note transcriber. Start from
/// [`kjarni_notes_config_default`]: its values are basic-pitch's own.
#[repr(C)]
pub struct KjarniNotesConfig {
    /// A note starts where an onset peak reaches this, from 0 to 1.
    pub onset_threshold: f32,
    /// A note lasts while its activity stays at or above this, from 0 to 1.
    pub frame_threshold: f32,
    /// Notes shorter than this many milliseconds are dropped.
    pub min_note_ms: f32,
    /// Notes below this frequency in Hz are ignored; 0 for no limit.
    pub min_frequency: f32,
    /// Notes at or above this frequency in Hz are ignored; 0 for no limit.
    pub max_frequency: f32,
    /// Non-zero also finds notes in the activity left after the onsets.
    pub melodia: i32,
    /// Non-zero suppresses download progress.
    pub quiet: i32,
}

/// The default configuration: onset threshold 0.5, frame threshold 0.3,
/// notes of at least 127.7 ms, no frequency limits, melodia on.
#[unsafe(no_mangle)]
pub extern "C" fn kjarni_notes_config_default() -> KjarniNotesConfig {
    KjarniNotesConfig {
        onset_threshold: 0.5,
        frame_threshold: 0.3,
        min_note_ms: 127.7,
        min_frequency: 0.0,
        max_frequency: 0.0,
        melodia: 1,
        quiet: 0,
    }
}

/// One note.
#[repr(C)]
pub struct KjarniNote {
    /// Seconds from the start of the recording.
    pub start: f64,
    pub end: f64,
    /// MIDI note number, 21 (A0) to 108 (C8).
    pub pitch: u32,
    /// 0 to 1; as a MIDI velocity, round(127 * amplitude).
    pub amplitude: f32,
    /// One per frame of the note, in thirds of a semitone from `pitch`.
    pub bends: *mut i32,
    pub bends_len: usize,
}

/// The notes in a recording. Free with [`kjarni_note_transcription_free`].
#[repr(C)]
pub struct KjarniNoteTranscription {
    /// By start time, then pitch.
    pub notes: *mut KjarniNote,
    pub len: usize,
    /// The recording's length in seconds.
    pub duration_secs: f64,
}

/// Frames of note activity, onsets and pitch contour, row by row. Free with
/// [`kjarni_note_frames_free`].
#[repr(C)]
pub struct KjarniNoteFrames {
    /// `frames * 88`: the probability each key, from MIDI 21, is sounding.
    pub note: *mut f32,
    /// `frames * 88`: the probability each key starts sounding.
    pub onset: *mut f32,
    /// `frames * 264`: pitch salience, three bins a semitone from MIDI 21.
    pub contour: *mut f32,
    pub frames: usize,
    /// The index of the first frame, counted from the start of the stream
    /// (0 for a recording).
    pub first_frame: usize,
}

/// Opaque handle to a note transcriber.
pub struct KjarniNotes {
    inner: NoteTranscriber,
}

/// Opaque handle to a live stream of frames.
pub struct KjarniNotesStream {
    inner: NoteStream,
}

fn fail(e: TranscriberError) -> KjarniErrorCode {
    set_last_error(e.to_string());
    error_code(&e)
}

fn boxed<T>(v: Vec<T>) -> *mut T {
    if v.is_empty() {
        ptr::null_mut()
    } else {
        Box::into_raw(v.into_boxed_slice()) as *mut T
    }
}

unsafe fn unbox<T>(p: *mut T, len: usize) {
    if !p.is_null() && len > 0 {
        let _ = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)) };
    }
}

impl KjarniNoteTranscription {
    fn empty() -> Self {
        Self {
            notes: ptr::null_mut(),
            len: 0,
            duration_secs: 0.0,
        }
    }

    fn from_result(t: NoteTranscription) -> Self {
        let notes: Vec<KjarniNote> = t
            .notes
            .into_iter()
            .map(|n| {
                let bends_len = n.bends.len();
                KjarniNote {
                    start: n.start,
                    end: n.end,
                    pitch: n.pitch as u32,
                    amplitude: n.amplitude,
                    bends: boxed(n.bends),
                    bends_len,
                }
            })
            .collect();
        let len = notes.len();
        Self {
            notes: boxed(notes),
            len,
            duration_secs: t.duration_secs,
        }
    }

    unsafe fn to_notes(&self) -> Vec<Note> {
        if self.notes.is_null() || self.len == 0 {
            return Vec::new();
        }
        let notes = unsafe { std::slice::from_raw_parts(self.notes, self.len) };
        notes
            .iter()
            .map(|n| Note {
                start: n.start,
                end: n.end,
                pitch: n.pitch.min(127) as u8,
                amplitude: n.amplitude,
                bends: if n.bends.is_null() || n.bends_len == 0 {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(n.bends, n.bends_len) }.to_vec()
                },
            })
            .collect()
    }
}

impl KjarniNoteFrames {
    fn empty() -> Self {
        Self {
            note: ptr::null_mut(),
            onset: ptr::null_mut(),
            contour: ptr::null_mut(),
            frames: 0,
            first_frame: 0,
        }
    }

    fn from_frames(f: NoteFrames, first_frame: usize) -> Self {
        let frames = f.note.nrows();
        Self {
            note: boxed(f.note.iter().copied().collect()),
            onset: boxed(f.onset.iter().copied().collect()),
            contour: boxed(f.contour.iter().copied().collect()),
            frames,
            first_frame,
        }
    }
}

/// Create a note transcriber. Downloads Basic Pitch (155 KB) on first use.
///
/// # Safety
///
/// - `config` must be null (defaults) or point to a valid config.
/// - `out` must be a valid, writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_notes_new(
    config: *const KjarniNotesConfig,
    out: *mut *mut KjarniNotes,
) -> KjarniErrorCode {
    crate::panic::guard("kjarni_notes_new", KjarniErrorCode::Panic, || unsafe {
        if out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        *out = ptr::null_mut();
        let default_config = kjarni_notes_config_default();
        let c = config.as_ref().unwrap_or(&default_config);
        if !(c.min_note_ms >= 0.0 && c.min_note_ms.is_finite()) {
            set_last_error(format!(
                "min_note_ms must be 0 or above, not {}",
                c.min_note_ms
            ));
            return KjarniErrorCode::InvalidConfig;
        }
        for (name, hz) in [
            ("min_frequency", c.min_frequency),
            ("max_frequency", c.max_frequency),
        ] {
            if !(hz >= 0.0 && hz.is_finite()) {
                set_last_error(format!("{name} must be 0 (no limit) or above, not {hz}"));
                return KjarniErrorCode::InvalidConfig;
            }
        }
        let mut builder = NoteTranscriber::builder()
            .onset_threshold(c.onset_threshold)
            .frame_threshold(c.frame_threshold)
            .min_note_ms(c.min_note_ms)
            .melodia(c.melodia != 0);
        if c.min_frequency > 0.0 {
            builder = builder.min_frequency(c.min_frequency);
        }
        if c.max_frequency > 0.0 {
            builder = builder.max_frequency(c.max_frequency);
        }
        if c.quiet != 0 {
            builder = builder.quiet();
        }
        match get_runtime().block_on(builder.build()) {
            Ok(inner) => {
                *out = Box::into_raw(Box::new(KjarniNotes { inner }));
                KjarniErrorCode::Ok
            }
            Err(e) => fail(e),
        }
    })
}

/// Free a note transcriber. Streams made from it stay usable.
///
/// # Safety
///
/// `notes` must be null, or a handle from `kjarni_notes_new` not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_notes_free(notes: *mut KjarniNotes) {
    crate::panic::guard("kjarni_notes_free", (), || unsafe {
        if !notes.is_null() {
            let _ = Box::from_raw(notes);
        }
    })
}

unsafe fn path_arg<'a>(path: *const c_char) -> Result<&'a str, KjarniErrorCode> {
    if path.is_null() {
        return Err(KjarniErrorCode::NullPointer);
    }
    unsafe { CStr::from_ptr(path) }
        .to_str()
        .map_err(|_| KjarniErrorCode::InvalidUtf8)
}

unsafe fn samples_arg<'a>(samples: *const f32, len: usize) -> Result<&'a [f32], KjarniErrorCode> {
    if len == 0 {
        Ok(&[])
    } else if samples.is_null() {
        Err(KjarniErrorCode::NullPointer)
    } else {
        Ok(unsafe { std::slice::from_raw_parts(samples, len) })
    }
}

unsafe fn transcribe_into(
    func: &'static str,
    notes: *const KjarniNotes,
    out: *mut KjarniNoteTranscription,
    run: impl FnOnce(&NoteTranscriber) -> Result<NoteTranscription, KjarniErrorCode>,
) -> KjarniErrorCode {
    crate::panic::guard(func, KjarniErrorCode::Panic, || unsafe {
        if notes.is_null() || out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        *out = KjarniNoteTranscription::empty();
        match run(&(*notes).inner) {
            Ok(t) => {
                *out = KjarniNoteTranscription::from_result(t);
                KjarniErrorCode::Ok
            }
            Err(code) => code,
        }
    })
}

/// The notes in an audio file (WAV, MP3, FLAC, OGG and the other formats the
/// transcriber reads).
///
/// # Safety
///
/// - `notes` must be a live handle; `path` a nul-terminated string.
/// - `out` must be a valid, writable pointer. It is written on success and on
///   failure; free it with `kjarni_note_transcription_free` either way.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_notes_transcribe_file(
    notes: *const KjarniNotes,
    path: *const c_char,
    out: *mut KjarniNoteTranscription,
) -> KjarniErrorCode {
    unsafe {
        transcribe_into("kjarni_notes_transcribe_file", notes, out, |t| {
            t.transcribe_file(path_arg(path)?).map_err(fail)
        })
    }
}

/// The notes in `len` mono samples at `sample_rate`.
///
/// # Safety
///
/// - `notes` must be a live handle; `samples` must point to `len` floats (or
///   be null with `len` 0).
/// - `out` as for `kjarni_notes_transcribe_file`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_notes_transcribe_audio(
    notes: *const KjarniNotes,
    samples: *const f32,
    len: usize,
    sample_rate: u32,
    out: *mut KjarniNoteTranscription,
) -> KjarniErrorCode {
    unsafe {
        transcribe_into("kjarni_notes_transcribe_audio", notes, out, |t| {
            t.transcribe(samples_arg(samples, len)?, sample_rate)
                .map_err(fail)
        })
    }
}

/// Free a transcription's notes and their bends.
///
/// # Safety
///
/// `transcription` must be one Kjarni wrote and not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_note_transcription_free(transcription: KjarniNoteTranscription) {
    crate::panic::guard("kjarni_note_transcription_free", (), || unsafe {
        if transcription.notes.is_null() || transcription.len == 0 {
            return;
        }
        let notes = Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            transcription.notes,
            transcription.len,
        ));
        for n in notes.iter() {
            unbox(n.bends, n.bends_len);
        }
    })
}

/// Write the notes as a standard MIDI file at `path`, as basic-pitch writes
/// one: 120 bpm, Electric Piano 1, pitch bends on notes that overlap no other.
///
/// # Safety
///
/// `transcription` must point to one Kjarni wrote; `path` must be a
/// nul-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_note_transcription_write_midi(
    transcription: *const KjarniNoteTranscription,
    path: *const c_char,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_note_transcription_write_midi",
        KjarniErrorCode::Panic,
        || unsafe {
            let Some(t) = transcription.as_ref() else {
                return KjarniErrorCode::NullPointer;
            };
            let path = match path_arg(path) {
                Ok(p) => p,
                Err(code) => return code,
            };
            let bytes = kjarni::notes::notes_to_midi(&t.to_notes());
            match std::fs::write(path, bytes) {
                Ok(()) => KjarniErrorCode::Ok,
                Err(e) => {
                    set_last_error(format!("writing {path}: {e}"));
                    KjarniErrorCode::Unknown
                }
            }
        },
    )
}

unsafe fn frames_into(
    func: &'static str,
    notes: *const KjarniNotes,
    out: *mut KjarniNoteFrames,
    run: impl FnOnce(&NoteTranscriber) -> Result<NoteFrames, KjarniErrorCode>,
) -> KjarniErrorCode {
    crate::panic::guard(func, KjarniErrorCode::Panic, || unsafe {
        if notes.is_null() || out.is_null() {
            return KjarniErrorCode::NullPointer;
        }
        *out = KjarniNoteFrames::empty();
        match run(&(*notes).inner) {
            Ok(f) => {
                *out = KjarniNoteFrames::from_frames(f, 0);
                KjarniErrorCode::Ok
            }
            Err(code) => code,
        }
    })
}

/// The raw frames of an audio file, one every 256 samples at 22,050 Hz.
///
/// # Safety
///
/// As for `kjarni_notes_transcribe_file`; free `out` with
/// `kjarni_note_frames_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_notes_frames_file(
    notes: *const KjarniNotes,
    path: *const c_char,
    out: *mut KjarniNoteFrames,
) -> KjarniErrorCode {
    unsafe {
        frames_into("kjarni_notes_frames_file", notes, out, |t| {
            t.frames_file(path_arg(path)?).map_err(fail)
        })
    }
}

/// The raw frames of `len` mono samples at `sample_rate`.
///
/// # Safety
///
/// As for `kjarni_notes_transcribe_audio`; free `out` with
/// `kjarni_note_frames_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_notes_frames_audio(
    notes: *const KjarniNotes,
    samples: *const f32,
    len: usize,
    sample_rate: u32,
    out: *mut KjarniNoteFrames,
) -> KjarniErrorCode {
    unsafe {
        frames_into("kjarni_notes_frames_audio", notes, out, |t| {
            t.frames(samples_arg(samples, len)?, sample_rate)
                .map_err(fail)
        })
    }
}

/// Free frames.
///
/// # Safety
///
/// `frames` must be one Kjarni wrote and not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_note_frames_free(frames: KjarniNoteFrames) {
    crate::panic::guard("kjarni_note_frames_free", (), || unsafe {
        let n = frames.frames;
        unbox(frames.note, n * 88);
        unbox(frames.onset, n * 88);
        unbox(frames.contour, n * 264);
    })
}

/// Start a live stream of mono audio at `sample_rate`. It shares the
/// transcriber's model and outlives it.
///
/// # Safety
///
/// `notes` must be a live handle; `out` a valid, writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_notes_stream_new(
    notes: *const KjarniNotes,
    sample_rate: u32,
    out: *mut *mut KjarniNotesStream,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_notes_stream_new",
        KjarniErrorCode::Panic,
        || unsafe {
            if notes.is_null() || out.is_null() {
                return KjarniErrorCode::NullPointer;
            }
            *out = ptr::null_mut();
            match (*notes).inner.stream(sample_rate) {
                Ok(inner) => {
                    *out = Box::into_raw(Box::new(KjarniNotesStream { inner }));
                    KjarniErrorCode::Ok
                }
                Err(e) => fail(e),
            }
        },
    )
}

/// Push `len` samples, any number at a time. `out` gets the frames they make
/// ready, often none (`frames` 0), each about 116 ms after its audio; free it
/// with `kjarni_note_frames_free`.
///
/// # Safety
///
/// - `stream` must be a live handle; `samples` must point to `len` floats
///   (or be null with `len` 0).
/// - `out` must be a valid, writable pointer. It is written on success and on
///   failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_notes_stream_push(
    stream: *mut KjarniNotesStream,
    samples: *const f32,
    len: usize,
    out: *mut KjarniNoteFrames,
) -> KjarniErrorCode {
    crate::panic::guard(
        "kjarni_notes_stream_push",
        KjarniErrorCode::Panic,
        || unsafe {
            if stream.is_null() || out.is_null() {
                return KjarniErrorCode::NullPointer;
            }
            *out = KjarniNoteFrames::empty();
            let samples = match samples_arg(samples, len) {
                Ok(s) => s,
                Err(code) => return code,
            };
            let first = (*stream).inner.frames();
            match (*stream).inner.push(samples) {
                Ok(Some(f)) => {
                    *out = KjarniNoteFrames::from_frames(f, first);
                    KjarniErrorCode::Ok
                }
                Ok(None) => KjarniErrorCode::Ok,
                Err(e) => fail(e),
            }
        },
    )
}

/// Free a stream.
///
/// # Safety
///
/// `stream` must be null, or a handle from `kjarni_notes_stream_new` not
/// already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kjarni_notes_stream_free(stream: *mut KjarniNotesStream) {
    crate::panic::guard("kjarni_notes_stream_free", (), || unsafe {
        if !stream.is_null() {
            let _ = Box::from_raw(stream);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn piano() -> CString {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../kjarni/tests/fixtures/piano_synth.wav");
        CString::new(p.to_str().unwrap()).unwrap()
    }

    fn quiet() -> KjarniNotesConfig {
        KjarniNotesConfig {
            quiet: 1,
            ..kjarni_notes_config_default()
        }
    }

    fn transcriber() -> *mut KjarniNotes {
        let mut n = ptr::null_mut();
        assert_eq!(
            unsafe { kjarni_notes_new(&quiet(), &mut n) },
            KjarniErrorCode::Ok
        );
        n
    }

    /// The C API gives what the Rust API does, notes and bends alike, and its
    /// MIDI file is the Rust one.
    #[test]
    fn a_file_gives_the_rust_notes_and_midi() {
        let want = get_runtime()
            .block_on(NoteTranscriber::builder().quiet().build())
            .unwrap()
            .transcribe_file(piano().to_str().unwrap())
            .unwrap();
        assert_eq!(want.notes.len(), 13);
        let n = transcriber();
        let mut t = KjarniNoteTranscription::empty();
        assert_eq!(
            unsafe { kjarni_notes_transcribe_file(n, piano().as_ptr(), &mut t) },
            KjarniErrorCode::Ok
        );
        assert_eq!((t.len, t.duration_secs), (13, want.duration_secs));
        assert_eq!(unsafe { t.to_notes() }, want.notes);

        let dir = std::env::temp_dir().join(format!("kjarni-notes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mid = dir.join("piano.mid");
        let path = CString::new(mid.to_str().unwrap()).unwrap();
        assert_eq!(
            unsafe { kjarni_note_transcription_write_midi(&t, path.as_ptr()) },
            KjarniErrorCode::Ok
        );
        assert_eq!(std::fs::read(&mid).unwrap(), want.to_midi());
        std::fs::remove_dir_all(&dir).unwrap();
        unsafe {
            kjarni_note_transcription_free(t);
            kjarni_notes_free(n);
        }
    }

    #[test]
    fn frames_and_a_stream_give_88_keys_a_frame() {
        let n = transcriber();
        let mut f = KjarniNoteFrames::empty();
        assert_eq!(
            unsafe { kjarni_notes_frames_file(n, piano().as_ptr(), &mut f) },
            KjarniErrorCode::Ok
        );
        assert_eq!((f.frames, f.first_frame), (215, 0));
        let note = unsafe { std::slice::from_raw_parts(f.note, f.frames * 88) };
        // The C major chord: C4, E4 and G4 are sounding half a second in.
        let held: Vec<usize> = (0..88)
            .filter(|&k| note[43 * 88 + k] > 0.5)
            .map(|k| k + 21)
            .collect();
        assert_eq!(held, vec![60, 64, 67]);
        unsafe { kjarni_note_frames_free(f) };

        let mut s = ptr::null_mut();
        assert_eq!(
            unsafe { kjarni_notes_stream_new(n, 22_050, &mut s) },
            KjarniErrorCode::Ok
        );
        unsafe { kjarni_notes_free(n) };
        let audio: Vec<f32> = (0..22_050)
            .map(|i| (i as f32 * 0.0627).sin() * 0.3)
            .collect();
        let mut next = 0;
        for piece in audio.chunks(2_000) {
            let mut f = KjarniNoteFrames::empty();
            assert_eq!(
                unsafe { kjarni_notes_stream_push(s, piece.as_ptr(), piece.len(), &mut f) },
                KjarniErrorCode::Ok
            );
            if f.frames > 0 {
                assert_eq!(f.first_frame, next);
                next += f.frames;
            }
            unsafe { kjarni_note_frames_free(f) };
        }
        assert!(next > 60, "{next} frames from a second");
        unsafe { kjarni_notes_stream_free(s) };
    }

    #[test]
    fn bad_arguments_are_errors() {
        let mut n = ptr::null_mut();
        for bad in [
            KjarniNotesConfig {
                onset_threshold: 2.0,
                ..quiet()
            },
            KjarniNotesConfig {
                min_frequency: -1.0,
                ..quiet()
            },
            KjarniNotesConfig {
                min_note_ms: f32::NAN,
                ..quiet()
            },
        ] {
            assert_eq!(
                unsafe { kjarni_notes_new(&bad, &mut n) },
                KjarniErrorCode::InvalidConfig
            );
            assert!(n.is_null());
        }
        let n = transcriber();
        let mut t = KjarniNoteTranscription::empty();
        assert_eq!(
            unsafe { kjarni_notes_transcribe_audio(n, ptr::null(), 4, 22_050, &mut t) },
            KjarniErrorCode::NullPointer
        );
        assert_eq!(
            unsafe { kjarni_notes_transcribe_audio(n, [0f32; 4].as_ptr(), 4, 0, &mut t) },
            KjarniErrorCode::InvalidConfig
        );
        let mut s = ptr::null_mut();
        assert_eq!(
            unsafe { kjarni_notes_stream_new(n, 0, &mut s) },
            KjarniErrorCode::InvalidConfig
        );
        unsafe { kjarni_notes_free(n) };
    }
}
