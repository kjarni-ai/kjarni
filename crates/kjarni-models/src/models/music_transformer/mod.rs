//! The Anticipatory Music Transformer: writes new notes into a stretch of a
//! song, around the notes already there before, during and after it.
//!
//! The network is GPT-2 over the arrival-time tokens in [`tokens`]. Sampling
//! follows `generate` in github.com/jthickstun/anticipation's
//! `anticipation/sample.py`: notes up to the start are the prompt, later ones
//! are placed a few seconds ahead of their time so the model writes towards
//! them, and each new note is three tokens, each masked to its own range,
//! with no note before the last one and at most 16 instruments in the song.
//! On top of that, [`Fill`] can keep the new notes to some instruments and
//! pitches.

pub mod tokens;

use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, anyhow, ensure};
use kjarni_transformers::WgpuContext;
use kjarni_transformers::cache::Cache;
use kjarni_transformers::decoder::prelude::*;
use kjarni_transformers::models::LanguageModel;
use kjarni_transformers::models::registry::{
    ModelType, WeightsFormat, download_model_files, get_default_cache_dir,
};
use kjarni_transformers::prelude::Device;
use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::models::gpt2::Gpt2Model;
use tokens::*;

/// A note, in seconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Note {
    pub start: f64,
    pub duration: f64,
    /// MIDI pitch, 0 to 127; for drums, which drum.
    pub pitch: u8,
    /// General MIDI program, 0 to 127. Ignored for drums.
    #[serde(default)]
    pub program: u8,
    #[serde(default)]
    pub drums: bool,
}

impl Note {
    /// The model's instrument number: the program, or 128 for drums.
    pub fn instrument(&self) -> u32 {
        if self.drums {
            DRUMS
        } else {
            self.program as u32
        }
    }

    fn triple(&self) -> Triple {
        // Python's round(): halves go to the even neighbour.
        let steps = |s: f64| (TIME_RESOLUTION as f64 * s).round_ties_even() as u32;
        [
            TIME_OFFSET + steps(self.start),
            DUR_OFFSET + steps(self.duration).min(MAX_DUR - 1),
            NOTE_OFFSET + MAX_PITCH * self.instrument() + self.pitch as u32,
        ]
    }

    fn from_triple(t: &Triple, shift: i64) -> Self {
        let note = t[2] - NOTE_OFFSET;
        let instrument = note / MAX_PITCH;
        Note {
            start: (time_of(t) + shift) as f64 / TIME_RESOLUTION as f64,
            duration: (t[1] - DUR_OFFSET) as f64 / TIME_RESOLUTION as f64,
            pitch: (note % MAX_PITCH) as u8,
            program: if instrument == DRUMS {
                0
            } else {
                instrument as u8
            },
            drums: instrument == DRUMS,
        }
    }
}

/// What to write.
#[derive(Debug, Clone)]
pub struct Fill {
    /// The song so far. Notes from `start` on are written around and kept.
    pub notes: Vec<Note>,
    /// Seconds.
    pub start: f64,
    pub end: f64,
    /// The instruments new notes may use (programs, 128 for drums); `None`
    /// for any.
    pub instruments: Option<Vec<u32>>,
    /// The pitches new notes may use, other than drums; `None` for any.
    pub pitches: Option<Vec<u8>>,
    /// Divides the logits; 1 leaves them, 0 takes the likeliest token.
    pub temperature: f32,
    /// Samples from the likeliest tokens that make up this much probability.
    pub top_p: f32,
    pub seed: u64,
    /// How many different fills to write, from seeds `seed`, `seed + 1`, ...
    pub count: usize,
}

impl Default for Fill {
    fn default() -> Self {
        Fill {
            notes: Vec::new(),
            start: 0.0,
            end: 0.0,
            instruments: None,
            pitches: None,
            temperature: 1.0,
            top_p: 0.95,
            seed: 0,
            count: 1,
        }
    }
}

/// How much of the song before the start is kept when it runs past the
/// model's 100 s: what the model reads at once covers less than that anyway.
const LEAD_SECONDS: i64 = 20;

/// Stops a fill that keeps writing notes at the same time.
const MAX_NEW_NOTES: usize = 8192;

/// How many times a suggestion that came back without a note is written
/// again.
const TAKE_DRAWS: usize = 8;

pub struct MusicTransformer {
    model: Gpt2Model,
    backend: AnyDecoderBackend,
}

impl MusicTransformer {
    /// Loads `model.safetensors` and `config.json` from `dir`; on the GPU,
    /// with `context`.
    pub fn from_pretrained(
        dir: &Path,
        device: Device,
        context: Option<Arc<WgpuContext>>,
    ) -> Result<Self> {
        let model = Gpt2Model::from_pretrained_without_tokenizer(dir, device, context, None)?;
        ensure!(
            model.vocab_size() == VOCAB_SIZE as usize,
            "{} has {} tokens, not the music transformer's {VOCAB_SIZE}",
            dir.display(),
            model.vocab_size()
        );
        let backend = AnyDecoderBackend::for_model(&model)?;
        Ok(Self { model, backend })
    }

    pub async fn from_registry(
        model_type: ModelType,
        cache_dir: Option<&Path>,
        device: Device,
        context: Option<Arc<WgpuContext>>,
        quiet: bool,
    ) -> Result<Self> {
        let cache_dir = cache_dir.map_or_else(get_default_cache_dir, Path::to_path_buf);
        let dir = model_type.cache_dir(&cache_dir);
        download_model_files(
            &dir,
            &model_type.info().paths,
            WeightsFormat::SafeTensors,
            quiet,
        )
        .await?;
        let context = match (device, context) {
            (Device::Wgpu, None) => Some(WgpuContext::new().await?),
            (_, context) => context,
        };
        Self::from_pretrained(&dir, device, context)
    }

    /// The logits after `seq`, run from an empty cache.
    pub async fn logits(&self, seq: &[u32]) -> Result<Array1<f32>> {
        let mut cache = self.model.new_cache(1, seq.len(), 1)?;
        let tokens = Array2::from_shape_vec((1, seq.len()), seq.to_vec())?;
        self.backend
            .prefill(&self.model, &tokens, cache.as_mut())
            .await
    }

    /// The logits at every position of `seq`, `[positions, vocab]`, run from
    /// an empty cache.
    pub async fn logits_at_every_position(&self, seq: &[u32]) -> Result<Array2<f32>> {
        let mut cache = self.model.new_cache(1, seq.len(), 1)?;
        self.backend
            .forward_batch(&self.model, seq, cache.as_mut())
            .await
    }

    /// Writes `fill.count` fills; each is only the new notes, in time order.
    pub async fn fill(&self, fill: &Fill) -> Result<Vec<Vec<Note>>> {
        let (written, shift) = self.fill_tokens(fill).await?;
        Ok(written
            .iter()
            .map(|w| {
                w.iter()
                    .filter(|t| t[2] != REST)
                    .map(|t| Note::from_triple(t, shift))
                    .collect()
            })
            .collect())
    }

    /// The tokens of each fill as the model writes them, rests included, and
    /// how far their times are moved back (see [`prepare`](Self::prepare)).
    ///
    /// A fill that writes only rests is written again with the same random
    /// generator, up to [`TAKE_DRAWS`] times: the model often leaves a part
    /// silent, as the reference sampler does, and a suggestion is asked for
    /// to have notes in it.
    pub async fn fill_tokens(&self, fill: &Fill) -> Result<(Vec<Vec<Triple>>, i64)> {
        let (prepared, shift) = Self::prepare(fill)?;
        let mut out = Vec::with_capacity(fill.count.max(1));
        for k in 0..fill.count.max(1) {
            let mut rng = StdRng::seed_from_u64(fill.seed.wrapping_add(k as u64));
            let mut written = self.write_tokens(&prepared, fill, &mut rng).await?;
            for _ in 1..TAKE_DRAWS {
                if fill.temperature <= 0.0 || written.iter().any(|t| t[2] != REST) {
                    break;
                }
                written = self.write_tokens(&prepared, fill, &mut rng).await?;
            }
            out.push(written);
        }
        Ok((out, shift))
    }

    /// The tokens for `fill`, and how far its times were moved back to fit
    /// in the model's 100 s, in steps.
    pub fn prepare(fill: &Fill) -> Result<(Prepared, i64)> {
        ensure!(
            fill.start >= 0.0 && fill.end > fill.start,
            "the fill must end after it starts"
        );
        for n in &fill.notes {
            ensure!(
                n.start >= 0.0 && n.duration >= 0.0 && n.pitch < 128 && n.program < 128,
                "a note has a negative time or a pitch or program over 127: {n:?}"
            );
        }
        if let Some(instruments) = &fill.instruments {
            ensure!(
                !instruments.is_empty() && instruments.iter().all(|&i| i < MAX_INSTR),
                "instruments are programs 0 to 127, or 128 for drums"
            );
        }
        let mut notes = fill.notes.clone();
        // Stable: notes at the same time keep the order they were given in.
        notes.sort_by(|a, b| a.start.total_cmp(&b.start));

        let start = (TIME_RESOLUTION as f64 * fill.start) as i64;
        let end = (TIME_RESOLUTION as f64 * fill.end) as i64;
        // Times past 100 s have no tokens: count from a little before the start.
        let shift = if end + DELTA < MAX_TIME as i64 {
            0
        } else {
            (start - LEAD_SECONDS * TIME_RESOLUTION).max(0)
        };
        ensure!(
            end - shift + DELTA < MAX_TIME as i64,
            "a fill can be at most {} s long",
            (MAX_TIME as i64 - DELTA - LEAD_SECONDS * TIME_RESOLUTION) / TIME_RESOLUTION
        );
        let shift_s = shift as f64 / TIME_RESOLUTION as f64;
        // Asked for some instruments, the notes of the others are controls,
        // as the reference sets up an accompaniment; asked for any, every
        // note is an input.
        let written = |n: &Note| {
            fill.instruments
                .as_ref()
                .is_none_or(|allowed| allowed.contains(&n.instrument()))
        };
        let mut inputs = Vec::new();
        let mut controls = Vec::new();
        for n in &notes {
            let t = (TIME_RESOLUTION as f64 * n.start).round_ties_even() as i64;
            if t < shift || t - shift >= MAX_TIME as i64 {
                continue;
            }
            let triple = Note {
                start: n.start - shift_s,
                ..*n
            }
            .triple();
            if written(n) {
                inputs.push(triple);
            } else {
                controls.push(triple.map(|x| x + CONTROL_OFFSET));
            }
        }
        Ok((
            tokens::prepare(&inputs, &controls, fill.start - shift_s, fill.end - shift_s),
            shift,
        ))
    }

    /// Samples notes after `p` until one starts at `p.end` or later, as the
    /// reference's `generate` does; only `fill`'s instruments, pitches,
    /// temperature and top_p are used. Rests included.
    pub async fn write_tokens(
        &self,
        p: &Prepared,
        fill: &Fill,
        rng: &mut StdRng,
    ) -> Result<Vec<Triple>> {
        let mut tokens = p.tokens.clone();
        let mut controls = p.controls.iter().copied().peekable();
        let mut current = p.current;
        let mut written = Vec::new();
        let mut cache = Window::new(self.model.new_cache(1, 1024, 1)?);
        let mut decode = self.backend.new_decode_token()?;
        loop {
            while let Some(c) = controls.next_if(|c| current >= time_of(c) - DELTA) {
                tokens.push(c);
            }
            let note = self
                .next_note(
                    p.z,
                    &tokens,
                    p.start.max(current),
                    fill,
                    rng,
                    &mut cache,
                    &mut decode,
                )
                .await?;
            let at = time_of(&note);
            if at >= p.end {
                break;
            }
            ensure!(at >= current, "a note was written before the last one");
            tokens.push(note);
            written.push(note);
            current = at;
            ensure!(
                written.len() < MAX_NEW_NOTES,
                "the fill kept writing notes without moving on"
            );
        }
        Ok(written)
    }

    #[allow(clippy::too_many_arguments)]
    async fn next_note(
        &self,
        z: u32,
        tokens: &[Triple],
        current: i64,
        fill: &Fill,
        rng: &mut StdRng,
        cache: &mut Window,
        decode: &mut <AnyDecoderBackend as DecoderGenerationBackend>::DecodeToken,
    ) -> Result<Triple> {
        let (mut seq, offset) = window(z, tokens);
        let mut note = [0u32; 3];
        for i in 0..3 {
            let mut logits = cache
                .logits(&self.backend, &self.model, &seq, decode)
                .await?
                .to_vec();
            mask_slot(&mut logits, i);
            match i {
                0 => mask_before(&mut logits, current - offset),
                2 => {
                    mask_instruments(&mut logits, tokens);
                    mask_choices(&mut logits, fill);
                    mask_sounding(&mut logits, tokens, note[0] as i64 + offset);
                }
                _ => {}
            }
            ensure!(
                logits.iter().any(|l| l.is_finite()),
                "no note can be written with these instruments and pitches; the song may \
                 already have the most instruments the model takes"
            );
            note[i] = sample(&mut logits, fill.temperature, fill.top_p, rng) as u32;
            seq.push(note[i]);
        }
        note[0] = (note[0] as i64 + offset) as u32;
        Ok(note)
    }
}

/// The KV cache with the tokens in it: a window that only grew by a few
/// tokens is extended, any other is run again from the start.
struct Window {
    cache: Box<dyn Cache>,
    held: Vec<u32>,
}

impl Window {
    fn new(cache: Box<dyn Cache>) -> Self {
        Self {
            cache,
            held: Vec::new(),
        }
    }

    async fn logits(
        &mut self,
        backend: &AnyDecoderBackend,
        model: &Gpt2Model,
        seq: &[u32],
        decode: &mut <AnyDecoderBackend as DecoderGenerationBackend>::DecodeToken,
    ) -> Result<Array1<f32>> {
        let extends = !self.held.is_empty()
            && seq.len() > self.held.len()
            && seq.len() - self.held.len() <= 3
            && seq.starts_with(&self.held);
        if extends {
            let mut logits = None;
            for &t in &seq[self.held.len()..] {
                backend.update_decode_token(decode, t)?;
                self.held.push(t);
                logits = Some(
                    backend
                        .decode_one(model, decode, self.held.len(), self.cache.as_mut())
                        .await?,
                );
            }
            return logits.ok_or_else(|| anyhow!("nothing to run"));
        }
        self.cache.clear();
        let tokens = Array2::from_shape_vec((1, seq.len()), seq.to_vec())?;
        let logits = backend.prefill(model, &tokens, self.cache.as_mut()).await?;
        self.held = seq.to_vec();
        Ok(logits)
    }
}

fn mask(logits: &mut [f32], range: std::ops::Range<u32>) {
    let end = (range.end as usize).min(logits.len());
    let start = (range.start as usize).min(end);
    logits[start..end].fill(f32::NEG_INFINITY);
}

/// Slot `i` of a note takes only its own kind of token, and never a control
/// or a special token.
fn mask_slot(logits: &mut [f32], i: usize) {
    mask(logits, CONTROL_OFFSET..VOCAB_SIZE);
    let (a, b) = match i {
        0 => (
            DUR_OFFSET..DUR_OFFSET + MAX_DUR,
            NOTE_OFFSET..NOTE_OFFSET + MAX_NOTE,
        ),
        1 => (
            TIME_OFFSET..TIME_OFFSET + MAX_TIME,
            NOTE_OFFSET..NOTE_OFFSET + MAX_NOTE,
        ),
        _ => (
            TIME_OFFSET..TIME_OFFSET + MAX_TIME,
            DUR_OFFSET..DUR_OFFSET + MAX_DUR,
        ),
    };
    mask(logits, a);
    mask(logits, b);
}

/// No note before `current` steps (counted in the window's time).
fn mask_before(logits: &mut [f32], current: i64) {
    if current > 0 {
        mask(logits, TIME_OFFSET..TIME_OFFSET + current as u32);
    }
}

/// Once the song has 15 instruments besides drums, only those may play.
fn mask_instruments(logits: &mut [f32], tokens: &[Triple]) {
    if instrument_count(tokens) < 15 {
        return;
    }
    for instrument in 0..MAX_INSTR {
        if !has_instrument(tokens, instrument) {
            let from = NOTE_OFFSET + instrument * MAX_PITCH;
            mask(logits, from..from + MAX_PITCH);
        }
    }
}

/// No note the song already has at `time`, of the same instrument and pitch:
/// the model would otherwise double a chord, as music with several tracks of
/// one instrument does, and once the chord is moved to the instrument asked
/// for it writes it over and over, hundreds of notes in a few seconds.
fn mask_sounding(logits: &mut [f32], tokens: &[Triple], time: i64) {
    for t in tokens.iter().rev() {
        if t[2] >= NOTE_OFFSET + MAX_NOTE || t[0] >= CONTROL_OFFSET {
            continue;
        }
        match time_of(t).cmp(&time) {
            std::cmp::Ordering::Equal => logits[t[2] as usize] = f32::NEG_INFINITY,
            std::cmp::Ordering::Less => break,
            std::cmp::Ordering::Greater => {}
        }
    }
}

/// The instruments and pitches the fill asks for.
fn mask_choices(logits: &mut [f32], fill: &Fill) {
    for instrument in 0..MAX_INSTR {
        let from = NOTE_OFFSET + instrument * MAX_PITCH;
        if let Some(allowed) = &fill.instruments
            && !allowed.contains(&instrument)
        {
            mask(logits, from..from + MAX_PITCH);
            continue;
        }
        if instrument == DRUMS {
            continue;
        }
        if let Some(pitches) = &fill.pitches {
            for pitch in 0..MAX_PITCH {
                if !pitches.contains(&(pitch as u8)) {
                    logits[(from + pitch) as usize] = f32::NEG_INFINITY;
                }
            }
        }
    }
}

/// Picks a token: from the likeliest ones that together reach `top_p`, as
/// transformers' nucleus filter keeps them, after dividing by `temperature`.
fn sample(logits: &mut [f32], temperature: f32, top_p: f32, rng: &mut StdRng) -> usize {
    let mut order: Vec<usize> = (0..logits.len())
        .filter(|&i| logits[i].is_finite())
        .collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    if temperature <= 0.0 {
        return order[0];
    }
    let peak = logits[order[0]];
    let probs: Vec<f64> = order
        .iter()
        .map(|&i| (((logits[i] - peak) / temperature) as f64).exp())
        .collect();
    let total: f64 = probs.iter().sum();
    // Keep each token while the ones before it come to no more than top_p.
    let mut kept = 1;
    let mut before = probs[0] / total;
    while kept < probs.len() && before <= top_p as f64 {
        before += probs[kept] / total;
        kept += 1;
    }
    let mass: f64 = probs[..kept].iter().sum();
    let mut r = rng.r#gen::<f64>() * mass;
    for (j, p) in probs[..kept].iter().enumerate() {
        r -= p;
        if r < 0.0 {
            return order[j];
        }
    }
    order[kept - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits_with(peaks: &[(usize, f32)]) -> Vec<f32> {
        let mut l = vec![-10.0; VOCAB_SIZE as usize];
        for &(i, v) in peaks {
            l[i] = v;
        }
        l
    }

    #[test]
    fn each_slot_takes_only_its_own_tokens() {
        for i in 0..3 {
            let mut l = vec![0.0; VOCAB_SIZE as usize];
            mask_slot(&mut l, i);
            let open: Vec<usize> = (0..l.len()).filter(|&j| l[j].is_finite()).collect();
            let (lo, hi) = match i {
                0 => (TIME_OFFSET, TIME_OFFSET + MAX_TIME),
                1 => (DUR_OFFSET, DUR_OFFSET + MAX_DUR),
                _ => (NOTE_OFFSET, NOTE_OFFSET + MAX_NOTE),
            };
            // A rest is not masked in any slot, as in the reference.
            assert!(
                open.iter()
                    .all(|&j| (lo as usize..hi as usize).contains(&j) || j == REST as usize),
                "slot {i}"
            );
            assert_eq!(open.len(), (hi - lo) as usize + 1, "slot {i}");
        }
    }

    #[test]
    fn a_tiny_top_p_keeps_only_the_likeliest_token() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..20 {
            let mut l = logits_with(&[(7, 3.0), (9, 2.9), (11, 1.0)]);
            assert_eq!(sample(&mut l, 1.0, 1e-9, &mut rng), 7);
        }
    }

    #[test]
    fn top_p_keeps_the_token_that_crosses_it() {
        // Two tokens at one half each: with top_p 0.5 the first comes to 0.5,
        // which is not over it, so the second is kept too.
        let mut rng = StdRng::seed_from_u64(3);
        let mut seen = [false; 2];
        for _ in 0..200 {
            let mut l = vec![f32::NEG_INFINITY; 4];
            l[1] = 0.0;
            l[2] = 0.0;
            let got = sample(&mut l, 1.0, 0.5, &mut rng);
            seen[got - 1] = true;
        }
        assert_eq!(seen, [true, true]);
    }

    #[test]
    fn the_same_seed_picks_the_same_tokens() {
        let pick = |seed| {
            let mut rng = StdRng::seed_from_u64(seed);
            (0..50)
                .map(|_| {
                    let mut l = logits_with(&[(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)]);
                    sample(&mut l, 1.0, 1.0, &mut rng)
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(pick(5), pick(5));
        assert_ne!(pick(5), pick(6));
    }

    /// Seed 6 of the bass line in #568: a six-note chord at 0.5 s, written
    /// three times over before this.
    #[test]
    fn a_note_already_at_that_time_is_not_written_again() {
        let bass = NOTE_OFFSET + 33 * MAX_PITCH;
        let tokens: Vec<Triple> = vec![
            [TIME_OFFSET, DUR_OFFSET + 50, bass + 36],
            // A control of the melody at the same time, and a rest.
            [
                CONTROL_OFFSET + 50,
                CONTROL_OFFSET + DUR_OFFSET + 50,
                CONTROL_OFFSET + NOTE_OFFSET + 64,
            ],
            [TIME_OFFSET + 50, DUR_OFFSET, REST],
            [TIME_OFFSET + 50, DUR_OFFSET + 50, bass + 60],
            [TIME_OFFSET + 50, DUR_OFFSET + 50, bass + 55],
        ];
        let mut l = vec![0.0; VOCAB_SIZE as usize];
        mask_sounding(&mut l, &tokens, 50);
        let closed: Vec<u32> = (0..l.len() as u32)
            .filter(|&j| !l[j as usize].is_finite())
            .collect();
        assert_eq!(closed, vec![bass + 55, bass + 60]);
        // At 0 s only the first note is there; later, none.
        let mut l = vec![0.0; VOCAB_SIZE as usize];
        mask_sounding(&mut l, &tokens[..1], 0);
        assert!(l[(bass + 36) as usize].is_infinite() && l[REST as usize].is_finite());
        let mut l = vec![0.0; VOCAB_SIZE as usize];
        mask_sounding(&mut l, &tokens, 100);
        assert!(l.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn choices_leave_only_the_asked_instruments_and_pitches() {
        let fill = Fill {
            instruments: Some(vec![32, DRUMS]),
            pitches: Some(vec![40, 43]),
            ..Fill::default()
        };
        let mut l = vec![0.0; VOCAB_SIZE as usize];
        mask_slot(&mut l, 2);
        mask_choices(&mut l, &fill);
        let open: Vec<u32> = (0..l.len() as u32)
            .filter(|&j| l[j as usize].is_finite())
            .collect();
        let bass = NOTE_OFFSET + 32 * MAX_PITCH;
        let drums = NOTE_OFFSET + DRUMS * MAX_PITCH;
        let mut want = vec![bass + 40, bass + 43];
        want.extend(drums..drums + MAX_PITCH);
        want.push(REST);
        assert_eq!(open, want);
    }

    #[test]
    fn notes_round_trip_through_tokens() {
        let n = Note {
            start: 1.25,
            duration: 0.5,
            pitch: 40,
            program: 33,
            drums: false,
        };
        assert_eq!(Note::from_triple(&n.triple(), 0), n);
        let d = Note {
            start: 0.0,
            duration: 0.1,
            pitch: 36,
            program: 0,
            drums: true,
        };
        assert_eq!(n.triple()[2], NOTE_OFFSET + 33 * 128 + 40);
        assert_eq!(
            Note::from_triple(&d.triple(), 100),
            Note { start: 1.0, ..d }
        );
    }

    #[test]
    fn a_late_fill_counts_from_twenty_seconds_before_it() {
        let notes: Vec<Note> = (0..200)
            .map(|i| Note {
                start: i as f64,
                duration: 0.5,
                pitch: 60,
                program: 0,
                drums: false,
            })
            .collect();
        let fill = Fill {
            notes,
            start: 150.0,
            end: 158.0,
            ..Fill::default()
        };
        let (p, shift) = MusicTransformer::prepare(&fill).unwrap();
        assert_eq!(shift, 13_000);
        assert_eq!((p.start, p.end), (2_000, 2_800));
        assert_eq!(time_of(&p.tokens[0]), 0, "the first kept note is at 130 s");
        let too_long = Fill { end: 230.0, ..fill };
        assert!(MusicTransformer::prepare(&too_long).is_err());
    }
}
