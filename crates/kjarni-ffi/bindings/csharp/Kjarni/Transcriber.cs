using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

namespace Kjarni
{
    /// <summary>
    /// One timed piece of a transcript, in seconds from the start.
    /// </summary>
    public record TranscriptSegment(float Start, float End, string Text);

    /// <summary>
    /// The result of transcribing audio.
    /// </summary>
    /// <param name="Text">The whole transcript.</param>
    /// <param name="Language">ISO code of the language transcribed: the one given, or the one detected.</param>
    /// <param name="DurationSecs">Length of the audio.</param>
    /// <param name="Segments">The transcript split into timed pieces.</param>
    public record Transcript(string Text, string Language, float DurationSecs, TranscriptSegment[] Segments)
    {
        /// <summary>
        /// Format this transcript as SubRip (<c>.srt</c>) subtitle text.
        /// Without segments, the whole text is one cue from 0 to the duration.
        /// </summary>
        /// <returns>The formatted SRT subtitles, or an empty string if there is no speech.</returns>
        public string ToSrt() => FormatTranscript(isVtt: false);

        /// <summary>
        /// Format this transcript as WebVTT (<c>.vtt</c>) subtitle text.
        /// Without segments, the whole text is one cue from 0 to the duration.
        /// </summary>
        /// <returns>The formatted WebVTT subtitles, beginning with <c>WEBVTT</c>.</returns>
        public string ToVtt() => FormatTranscript(isVtt: true);

        /// <summary>
        /// Format timed segments as SubRip (<c>.srt</c>) subtitle text, wrapping long
        /// segments on word boundaries at 42 characters per line and 2 lines per cue.
        /// </summary>
        /// <param name="segments">Timed transcription segments.</param>
        /// <returns>The formatted SRT subtitles.</returns>
        public static string ToSrt(IReadOnlyList<TranscriptSegment> segments)
        {
            if (segments == null) throw new ArgumentNullException(nameof(segments));
            return FormatSubtitles(segments, isVtt: false);
        }

        /// <summary>
        /// Format timed segments as WebVTT (<c>.vtt</c>) subtitle text, wrapping long
        /// segments on word boundaries at 42 characters per line and 2 lines per cue.
        /// </summary>
        /// <param name="segments">Timed transcription segments.</param>
        /// <returns>The formatted WebVTT subtitles.</returns>
        public static string ToVtt(IReadOnlyList<TranscriptSegment> segments)
        {
            if (segments == null) throw new ArgumentNullException(nameof(segments));
            return FormatSubtitles(segments, isVtt: true);
        }

        private static IntPtr AllocUtf8(string? text)
        {
            if (string.IsNullOrEmpty(text)) return IntPtr.Zero;
            var byteCount = Encoding.UTF8.GetByteCount(text);
            var bytes = new byte[byteCount + 1];
            Encoding.UTF8.GetBytes(text, 0, text.Length, bytes, 0);
            var ptr = Marshal.AllocHGlobal(bytes.Length);
            Marshal.Copy(bytes, 0, ptr, bytes.Length);
            return ptr;
        }

        /// <summary>The segments as native structs; their texts are in <paramref name="textPtrs"/>, to free.</summary>
        private static Native.KjarniTranscriptionSegment[] NativeSegments(
            IReadOnlyList<TranscriptSegment> segments, List<IntPtr> textPtrs)
        {
            var nativeSegs = new Native.KjarniTranscriptionSegment[segments.Count];
            for (int i = 0; i < segments.Count; i++)
            {
                var seg = segments[i];
                var text = AllocUtf8(seg.Text);
                textPtrs.Add(text);
                nativeSegs[i] = new Native.KjarniTranscriptionSegment
                {
                    Start = seg.Start,
                    End = seg.End,
                    Text = text,
                };
            }
            return nativeSegs;
        }

        private static void FreeAll(List<IntPtr> ptrs)
        {
            foreach (var p in ptrs)
                if (p != IntPtr.Zero) Marshal.FreeHGlobal(p);
        }

        private static string FormatSubtitles(IReadOnlyList<TranscriptSegment> segments, bool isVtt)
        {
            if (segments.Count == 0)
            {
                Native.CheckError(isVtt
                    ? Native.kjarni_transcription_to_vtt(null, UIntPtr.Zero, out var emptyPtr)
                    : Native.kjarni_transcription_to_srt(null, UIntPtr.Zero, out emptyPtr));
                return Native.TakeString(emptyPtr);
            }

            var owned = new List<IntPtr>();
            try
            {
                var nativeSegs = NativeSegments(segments, owned);
                Native.CheckError(isVtt
                    ? Native.kjarni_transcription_to_vtt(nativeSegs, (UIntPtr)nativeSegs.Length, out var resultPtr)
                    : Native.kjarni_transcription_to_srt(nativeSegs, (UIntPtr)nativeSegs.Length, out resultPtr));
                return Native.TakeString(resultPtr);
            }
            finally
            {
                FreeAll(owned);
            }
        }

        private string FormatTranscript(bool isVtt)
        {
            var segments = Segments ?? Array.Empty<TranscriptSegment>();
            var owned = new List<IntPtr>();
            var pin = default(GCHandle);
            try
            {
                var nativeSegs = NativeSegments(segments, owned);
                pin = GCHandle.Alloc(nativeSegs, GCHandleType.Pinned);
                var text = AllocUtf8(Text);
                owned.Add(text);
                var transcription = new Native.KjarniTranscription
                {
                    Text = text,
                    Language = IntPtr.Zero,
                    DurationSecs = DurationSecs,
                    Segments = nativeSegs.Length == 0 ? IntPtr.Zero : pin.AddrOfPinnedObject(),
                    Len = (UIntPtr)nativeSegs.Length,
                };
                Native.CheckError(isVtt
                    ? Native.kjarni_transcription_vtt(ref transcription, out var resultPtr)
                    : Native.kjarni_transcription_srt(ref transcription, out resultPtr));
                return Native.TakeString(resultPtr);
            }
            finally
            {
                if (pin.IsAllocated) pin.Free();
                FreeAll(owned);
            }
        }
    }

    /// <summary>
    /// Speech to text with Whisper.
    /// </summary>
    /// <example>
    /// <code>
    /// using var transcriber = new Transcriber(language: "en");
    /// var t = transcriber.TranscribeFile("meeting.wav");
    /// Console.WriteLine(t.Text);
    /// </code>
    /// </example>
    public class Transcriber : IDisposable
    {
        private IntPtr _handle;
        private bool _disposed;

        /// <summary>
        /// Load a Whisper model, downloading it on first use.
        /// </summary>
        /// <param name="model">Model name, e.g. "whisper-small" (the default) or "whisper-large-v3".</param>
        /// <param name="language">ISO code such as "en" or "is"; null detects it from the audio.</param>
        /// <param name="translate">Translate the speech into English instead of transcribing it.</param>
        /// <param name="device">Compute device - "cpu" or "gpu".</param>
        /// <param name="quiet">Suppress progress output.</param>
        /// <param name="modelPath">A local folder holding a Whisper model in the Hugging Face layout. Used instead of <paramref name="model"/> when given.</param>
        public Transcriber(
            string? model = null,
            string? language = null,
            bool translate = false,
            string device = "cpu",
            bool quiet = false,
            string? modelPath = null)
        {
            var config = Native.kjarni_transcriber_config_default();
            config.Device = device == "gpu" ? KjarniDevice.Gpu : KjarniDevice.Cpu;
            config.Translate = translate ? 1 : 0;
            config.Quiet = quiet ? 1 : 0;

            var modelPtr = Native.Utf8OrNull(model);
            var languagePtr = Native.Utf8OrNull(language);
            var modelPathPtr = Native.Utf8OrNull(modelPath);
            try
            {
                config.ModelPath = modelPathPtr;
                if (modelPtr != IntPtr.Zero) config.ModelName = modelPtr;
                config.Language = languagePtr;
                Native.CheckError(Native.kjarni_transcriber_new(ref config, out _handle));
            }
            finally
            {
                Marshal.FreeCoTaskMem(modelPtr);
                Marshal.FreeCoTaskMem(languagePtr);
                Marshal.FreeCoTaskMem(modelPathPtr);
            }
        }

        /// <summary>
        /// Transcribe a wav, mp3, flac, ogg, m4a, mp4 or aac file.
        /// </summary>
        public Transcript TranscribeFile(string path)
        {
            ThrowIfDisposed();
            Native.CheckError(Native.kjarni_transcriber_transcribe_file(_handle, path, out var raw));
            return Take(raw);
        }

        /// <summary>
        /// Transcribe mono samples in -1..1 at any sample rate; they are resampled to 16 kHz.
        /// </summary>
        public Transcript Transcribe(float[] samples, int sampleRate)
        {
            ThrowIfDisposed();
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "sample rate must be positive");
            Native.CheckError(Native.kjarni_transcriber_transcribe_pcm(
                _handle, samples, (UIntPtr)samples.Length, (uint)sampleRate, out var raw));
            return Take(raw);
        }

        /// <summary>
        /// Start transcribing audio as it is recorded, such as from a microphone: push mono
        /// samples at <paramref name="sampleRate"/> as they arrive and get back the words they
        /// complete, about half a second behind the speech. Needs a streaming model,
        /// "kyutai-stt-1b-en-fr"; Whisper and Qwen3-ASR throw.
        /// </summary>
        public LiveTranscription Live(int sampleRate)
        {
            ThrowIfDisposed();
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "sample rate must be positive");
            Native.CheckError(Native.kjarni_transcriber_live(_handle, (uint)sampleRate, out var live));
            return new LiveTranscription(live);
        }

        private static Transcript Take(Native.KjarniTranscription raw)
        {
            try
            {
                var len = (int)raw.Len;
                var segments = new TranscriptSegment[len];
                var size = Marshal.SizeOf<Native.KjarniTranscriptionSegment>();
                for (int i = 0; i < len; i++)
                {
                    var s = Marshal.PtrToStructure<Native.KjarniTranscriptionSegment>(IntPtr.Add(raw.Segments, i * size));
                    segments[i] = new TranscriptSegment(s.Start, s.End, PtrToString(s.Text));
                }
                return new Transcript(PtrToString(raw.Text), PtrToString(raw.Language), raw.DurationSecs, segments);
            }
            finally
            {
                Native.kjarni_transcription_free(raw);
            }
        }

        private static string PtrToString(IntPtr p) =>
            p == IntPtr.Zero ? "" : Marshal.PtrToStringUTF8(p) ?? "";

        /// <summary>Releases the native model. The object cannot be used afterwards.</summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                if (_handle != IntPtr.Zero)
                {
                    Native.kjarni_transcriber_free(_handle);
                    _handle = IntPtr.Zero;
                }
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }

        /// <summary>Releases the native model if <see cref="Dispose"/> was not called.</summary>
        ~Transcriber()
        {
            Dispose();
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(Transcriber));
        }
    }

    /// <summary>
    /// A word heard live, and when it was spoken, in seconds from the session's start.
    /// </summary>
    public record LiveWord(string Text, float Start);

    /// <summary>
    /// A transcription fed audio as it is recorded, from <see cref="Transcriber.Live"/>.
    /// Dispose it when done; call <see cref="Finish"/> first for the words after the last
    /// of the audio.
    /// </summary>
    public sealed class LiveTranscription : IDisposable
    {
        private IntPtr _handle;

        internal LiveTranscription(IntPtr handle)
        {
            _handle = handle;
        }

        /// <summary>
        /// Add mono samples in -1..1 at the session's sample rate, any number at a time, and
        /// get the words they complete, possibly none.
        /// </summary>
        public unsafe IReadOnlyList<LiveWord> Push(ReadOnlySpan<float> samples)
        {
            ThrowIfDisposed();
            Native.KjarniLiveWords raw;
            fixed (float* ptr = samples)
            {
                Native.CheckError(Native.kjarni_live_push(_handle, ptr, (UIntPtr)samples.Length, out raw));
            }
            return Take(raw);
        }

        /// <summary>
        /// End the session and get the words still to come. Pushing afterwards throws.
        /// </summary>
        public IReadOnlyList<LiveWord> Finish()
        {
            ThrowIfDisposed();
            Native.CheckError(Native.kjarni_live_finish(_handle, out var raw));
            return Take(raw);
        }

        private static IReadOnlyList<LiveWord> Take(Native.KjarniLiveWords raw)
        {
            try
            {
                var len = (int)raw.Len;
                var words = new LiveWord[len];
                var size = Marshal.SizeOf<Native.KjarniLiveWord>();
                for (int i = 0; i < len; i++)
                {
                    var w = Marshal.PtrToStructure<Native.KjarniLiveWord>(IntPtr.Add(raw.Words, i * size));
                    words[i] = new LiveWord(
                        w.Text == IntPtr.Zero ? "" : Marshal.PtrToStringUTF8(w.Text) ?? "", w.Start);
                }
                return words;
            }
            finally
            {
                Native.kjarni_live_words_free(raw);
            }
        }

        /// <summary>Releases the session.</summary>
        public void Dispose()
        {
            if (_handle != IntPtr.Zero)
            {
                Native.kjarni_live_free(_handle);
                _handle = IntPtr.Zero;
            }
            GC.SuppressFinalize(this);
        }

        /// <summary>Releases the session if <see cref="Dispose"/> was not called.</summary>
        ~LiveTranscription()
        {
            Dispose();
        }

        private void ThrowIfDisposed()
        {
            if (_handle == IntPtr.Zero)
                throw new ObjectDisposedException(nameof(LiveTranscription));
        }
    }
}
