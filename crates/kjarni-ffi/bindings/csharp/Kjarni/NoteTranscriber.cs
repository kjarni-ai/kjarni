using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace Kjarni
{
    /// <summary>One note.</summary>
    public sealed class Note
    {
        private static readonly string[] Names = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };

        /// <summary>Seconds from the start of the recording.</summary>
        public double Start { get; }

        /// <summary>Seconds from the start of the recording.</summary>
        public double End { get; }

        /// <summary>MIDI note number, 21 (A0) to 108 (C8).</summary>
        public int Pitch { get; }

        /// <summary>0 to 1; as a MIDI velocity, round(127 * amplitude).</summary>
        public float Amplitude { get; }

        /// <summary>One per frame of the note, in thirds of a semitone from <see cref="Pitch"/>.</summary>
        public IReadOnlyList<int> Bends { get; }

        /// <summary>The note's name, such as "C4" for MIDI 60.</summary>
        public string Name => $"{Names[Pitch % 12]}{Pitch / 12 - 1}";

        /// <summary>A note, for <see cref="NoteTranscription.WriteMidi"/>.</summary>
        public Note(double start, double end, int pitch, float amplitude, IReadOnlyList<int>? bends = null)
        {
            Start = start;
            End = end;
            Pitch = pitch;
            Amplitude = amplitude;
            Bends = bends ?? Array.Empty<int>();
        }
    }

    /// <summary>The notes in a recording.</summary>
    public sealed class NoteTranscription
    {
        /// <summary>By start time, then pitch.</summary>
        public IReadOnlyList<Note> Notes { get; }

        /// <summary>The recording's length in seconds.</summary>
        public double DurationSecs { get; }

        /// <summary>Notes, for <see cref="WriteMidi"/>.</summary>
        public NoteTranscription(IReadOnlyList<Note> notes, double durationSecs)
        {
            Notes = notes;
            DurationSecs = durationSecs;
        }

        /// <summary>
        /// Write the notes as a standard MIDI file, as basic-pitch writes one: 120 bpm,
        /// Electric Piano 1, pitch bends on notes that overlap no other.
        /// </summary>
        public void WriteMidi(string path)
        {
            var size = Marshal.SizeOf<Native.KjarniNote>();
            var allocated = new List<IntPtr>();
            var notes = Notes.Count == 0 ? IntPtr.Zero : Marshal.AllocHGlobal(size * Notes.Count);
            try
            {
                for (int i = 0; i < Notes.Count; i++)
                {
                    var n = Notes[i];
                    var bends = IntPtr.Zero;
                    if (n.Bends.Count > 0)
                    {
                        var copy = new int[n.Bends.Count];
                        for (int b = 0; b < copy.Length; b++) copy[b] = n.Bends[b];
                        bends = Marshal.AllocHGlobal(sizeof(int) * copy.Length);
                        allocated.Add(bends);
                        Marshal.Copy(copy, 0, bends, copy.Length);
                    }
                    var raw = new Native.KjarniNote
                    {
                        Start = n.Start,
                        End = n.End,
                        Pitch = (uint)n.Pitch,
                        Amplitude = n.Amplitude,
                        Bends = bends,
                        BendsLen = (UIntPtr)n.Bends.Count,
                    };
                    Marshal.StructureToPtr(raw, notes + i * size, false);
                }
                var t = new Native.KjarniNoteTranscription
                {
                    Notes = notes,
                    Len = (UIntPtr)Notes.Count,
                    DurationSecs = DurationSecs,
                };
                Native.CheckError(Native.kjarni_note_transcription_write_midi(ref t, path));
            }
            finally
            {
                foreach (var p in allocated) Marshal.FreeHGlobal(p);
                if (notes != IntPtr.Zero) Marshal.FreeHGlobal(notes);
            }
        }

        internal static NoteTranscription Take(Native.KjarniNoteTranscription native)
        {
            try
            {
                var len = (int)native.Len;
                var size = Marshal.SizeOf<Native.KjarniNote>();
                var notes = new Note[len];
                for (int i = 0; i < len; i++)
                {
                    var n = Marshal.PtrToStructure<Native.KjarniNote>(native.Notes + i * size);
                    var bends = new int[(int)n.BendsLen];
                    if (bends.Length > 0) Marshal.Copy(n.Bends, bends, 0, bends.Length);
                    notes[i] = new Note(n.Start, n.End, (int)n.Pitch, n.Amplitude, bends);
                }
                return new NoteTranscription(notes, native.DurationSecs);
            }
            finally
            {
                Native.kjarni_note_transcription_free(native);
            }
        }
    }

    /// <summary>
    /// Frames of note activity, onsets and pitch contour: one every 256 samples at
    /// 22,050 Hz (about 11.6 ms).
    /// </summary>
    public sealed class NoteFrames
    {
        /// <summary>Keys in a row of <see cref="Note"/> and <see cref="Onset"/>, from MIDI 21.</summary>
        public const int Keys = 88;

        /// <summary>Bins in a row of <see cref="Contour"/>, three a semitone from MIDI 21.</summary>
        public const int ContourBins = 264;

        /// <summary><c>Frames * 88</c>, row by row: the probability each key is sounding.</summary>
        public float[] Note { get; }

        /// <summary><c>Frames * 88</c>: the probability each key starts sounding.</summary>
        public float[] Onset { get; }

        /// <summary><c>Frames * 264</c>: pitch salience.</summary>
        public float[] Contour { get; }

        /// <summary>How many frames there are.</summary>
        public int Frames { get; }

        /// <summary>The index of the first frame from the start of the stream (0 for a recording).</summary>
        public long FirstFrame { get; }

        private NoteFrames(float[] note, float[] onset, float[] contour, int frames, long firstFrame)
        {
            Note = note;
            Onset = onset;
            Contour = contour;
            Frames = frames;
            FirstFrame = firstFrame;
        }

        /// <summary>The probability that MIDI note <paramref name="pitch"/> is sounding in <paramref name="frame"/>.</summary>
        public float Sounding(int frame, int pitch) => Note[frame * Keys + pitch - 21];

        internal static NoteFrames Take(KjarniErrorCode code, Native.KjarniNoteFrames native)
        {
            NoteFrames result;
            try
            {
                var frames = (int)native.Frames;
                result = new NoteFrames(
                    Copy(native.Note, frames * Keys),
                    Copy(native.Onset, frames * Keys),
                    Copy(native.Contour, frames * ContourBins),
                    frames,
                    (long)native.FirstFrame);
            }
            finally
            {
                Native.kjarni_note_frames_free(native);
            }
            Native.CheckError(code);
            return result;
        }

        private static float[] Copy(IntPtr p, int len)
        {
            var a = new float[len];
            if (len > 0) Marshal.Copy(p, a, 0, len);
            return a;
        }
    }

    /// <summary>
    /// Which notes are played in a recording (piano, guitar, voice...), with Basic Pitch
    /// (155 KB, CPU), as Spotify's basic-pitch finds them.
    /// </summary>
    /// <example>
    /// <code>
    /// using var notes = new NoteTranscriber();
    /// var song = notes.Transcribe("piano.wav");
    /// foreach (var n in song.Notes)
    ///     Console.WriteLine($"{n.Start:F2} {n.Name}");
    /// song.WriteMidi("piano.mid");
    /// </code>
    /// </example>
    public class NoteTranscriber : IDisposable
    {
        private IntPtr _handle;
        private bool _disposed;

        /// <summary>Load the model, downloading it (155 KB) on first use.</summary>
        /// <param name="onsetThreshold">A note starts where an onset peak reaches this, from 0 to 1; lower finds more notes, and more that are not there.</param>
        /// <param name="frameThreshold">A note lasts while its activity stays at or above this.</param>
        /// <param name="minNoteMs">Notes shorter than this are dropped.</param>
        /// <param name="minFrequency">Notes below this frequency in Hz are ignored.</param>
        /// <param name="maxFrequency">Notes at or above this frequency in Hz are ignored.</param>
        /// <param name="melodia">Also find notes in the activity left after the onsets.</param>
        /// <param name="quiet">Suppress download progress.</param>
        public NoteTranscriber(
            float onsetThreshold = 0.5f,
            float frameThreshold = 0.3f,
            float minNoteMs = 127.7f,
            float? minFrequency = null,
            float? maxFrequency = null,
            bool melodia = true,
            bool quiet = false)
        {
            if (minFrequency is <= 0)
                throw new ArgumentOutOfRangeException(nameof(minFrequency), "minFrequency must be above 0");
            if (maxFrequency is <= 0)
                throw new ArgumentOutOfRangeException(nameof(maxFrequency), "maxFrequency must be above 0");
            var config = Native.kjarni_notes_config_default();
            config.OnsetThreshold = onsetThreshold;
            config.FrameThreshold = frameThreshold;
            config.MinNoteMs = minNoteMs;
            config.MinFrequency = minFrequency ?? 0f;
            config.MaxFrequency = maxFrequency ?? 0f;
            config.Melodia = melodia ? 1 : 0;
            config.Quiet = quiet ? 1 : 0;
            Native.CheckError(Native.kjarni_notes_new(ref config, out _handle));
        }

        /// <summary>The notes in an audio file (WAV, MP3, FLAC, OGG and others).</summary>
        public NoteTranscription Transcribe(string path)
        {
            ThrowIfDisposed();
            var code = Native.kjarni_notes_transcribe_file(_handle, path, out var native);
            var result = NoteTranscription.Take(native);
            Native.CheckError(code);
            return result;
        }

        /// <summary>The notes in mono samples in -1..1 at any sample rate.</summary>
        public NoteTranscription Transcribe(float[] samples, int sampleRate)
        {
            ThrowIfDisposed();
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "sampleRate must be above 0");
            var code = Native.kjarni_notes_transcribe_audio(
                _handle, samples, (UIntPtr)samples.Length, (uint)sampleRate, out var native);
            var result = NoteTranscription.Take(native);
            Native.CheckError(code);
            return result;
        }

        /// <summary>The raw frames of an audio file.</summary>
        public NoteFrames Frames(string path)
        {
            ThrowIfDisposed();
            var code = Native.kjarni_notes_frames_file(_handle, path, out var native);
            return NoteFrames.Take(code, native);
        }

        /// <summary>The raw frames of mono samples at any sample rate.</summary>
        public NoteFrames Frames(float[] samples, int sampleRate)
        {
            ThrowIfDisposed();
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "sampleRate must be above 0");
            var code = Native.kjarni_notes_frames_audio(
                _handle, samples, (UIntPtr)samples.Length, (uint)sampleRate, out var native);
            return NoteFrames.Take(code, native);
        }

        /// <summary>A live stream of mono audio at <paramref name="sampleRate"/>. It outlives the transcriber.</summary>
        public NoteStream Stream(int sampleRate = 22050)
        {
            ThrowIfDisposed();
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "sampleRate must be above 0");
            Native.CheckError(Native.kjarni_notes_stream_new(_handle, (uint)sampleRate, out var stream));
            return new NoteStream(stream);
        }

        /// <summary>Releases the native model. Streams made from it keep working.</summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                if (_handle != IntPtr.Zero)
                {
                    Native.kjarni_notes_free(_handle);
                    _handle = IntPtr.Zero;
                }
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }

        /// <summary>Releases the native model if <see cref="Dispose"/> was not called.</summary>
        ~NoteTranscriber()
        {
            Dispose();
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(NoteTranscriber));
        }
    }

    /// <summary>
    /// Note frames over a live stream: push samples as they arrive, in any amounts. Each
    /// frame comes about 116 ms after its audio.
    /// </summary>
    public class NoteStream : IDisposable
    {
        private IntPtr _handle;
        private bool _disposed;

        internal NoteStream(IntPtr handle)
        {
            _handle = handle;
        }

        /// <summary>The frames these samples make ready, often none.</summary>
        public NoteFrames Push(float[] samples)
        {
            ThrowIfDisposed();
            var code = Native.kjarni_notes_stream_push(_handle, samples, (UIntPtr)samples.Length, out var native);
            return NoteFrames.Take(code, native);
        }

        /// <summary>Releases the stream. The object cannot be used afterwards.</summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                if (_handle != IntPtr.Zero)
                {
                    Native.kjarni_notes_stream_free(_handle);
                    _handle = IntPtr.Zero;
                }
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }

        /// <summary>Releases the stream if <see cref="Dispose"/> was not called.</summary>
        ~NoteStream()
        {
            Dispose();
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(NoteStream));
        }
    }
}
