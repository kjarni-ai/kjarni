using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;

namespace Kjarni
{
    /// <summary>One stretch of speech.</summary>
    /// <param name="Start">Seconds from the start of the recording.</param>
    /// <param name="End">Seconds from the start of the recording.</param>
    public readonly record struct SpeechSegment(float Start, float End);

    /// <summary>When anyone speaks in a recording.</summary>
    public sealed class SpeechDetection
    {
        /// <summary>In order, not overlapping.</summary>
        public IReadOnlyList<SpeechSegment> Segments { get; }

        /// <summary>The recording's length in seconds.</summary>
        public float DurationSecs { get; }

        /// <summary>Seconds of speech in all.</summary>
        public float SpeechSecs => Segments.Sum(s => s.End - s.Start);

        internal SpeechDetection(IReadOnlyList<SpeechSegment> segments, float durationSecs)
        {
            Segments = segments;
            DurationSecs = durationSecs;
        }

        internal static SpeechDetection Take(Native.KjarniSpeechDetection native)
        {
            try
            {
                var len = (int)native.Len;
                var size = Marshal.SizeOf<Native.KjarniSpeechSegment>();
                var segments = new SpeechSegment[len];
                for (int i = 0; i < len; i++)
                {
                    var s = Marshal.PtrToStructure<Native.KjarniSpeechSegment>(native.Segments + i * size);
                    segments[i] = new SpeechSegment(s.Start, s.End);
                }
                return new SpeechDetection(segments, native.DurationSecs);
            }
            finally
            {
                Native.kjarni_speech_detection_free(native);
            }
        }
    }

    /// <summary>
    /// When anyone speaks in a recording, with Silero VAD (1.2 MB, one CPU thread).
    /// </summary>
    /// <example>
    /// <code>
    /// using var vad = new VoiceDetector();
    /// foreach (var s in vad.Detect("meeting.wav").Segments)
    ///     Console.WriteLine($"{s.Start:F2} - {s.End:F2}");
    /// </code>
    /// </example>
    public class VoiceDetector : IDisposable
    {
        private IntPtr _handle;
        private bool _disposed;
        private readonly float _threshold;

        /// <summary>Load the model, downloading it (1.2 MB) on first use.</summary>
        /// <param name="threshold">Speech starts where the probability reaches this, from 0 to 1; higher takes less noise for speech and misses more quiet speech.</param>
        /// <param name="minSpeechMs">Speech shorter than this is dropped.</param>
        /// <param name="minSilenceMs">Speech ends only after this much silence.</param>
        /// <param name="speechPadMs">Added before and after each segment, without overlapping the next.</param>
        /// <param name="maxSpeechSecs">Longer speech is split, at its longest pause when it has one.</param>
        /// <param name="quiet">Suppress download progress.</param>
        public VoiceDetector(
            float threshold = 0.5f,
            int minSpeechMs = 250,
            int minSilenceMs = 100,
            int speechPadMs = 30,
            float? maxSpeechSecs = null,
            bool quiet = false)
        {
            if (minSpeechMs < 0) throw new ArgumentOutOfRangeException(nameof(minSpeechMs));
            if (minSilenceMs < 0) throw new ArgumentOutOfRangeException(nameof(minSilenceMs));
            if (speechPadMs < 0) throw new ArgumentOutOfRangeException(nameof(speechPadMs));
            if (maxSpeechSecs is <= 0)
                throw new ArgumentOutOfRangeException(nameof(maxSpeechSecs), "maxSpeechSecs must be above 0");
            var config = Native.kjarni_vad_config_default();
            config.Threshold = threshold;
            config.MinSpeechMs = (uint)minSpeechMs;
            config.MinSilenceMs = (uint)minSilenceMs;
            config.SpeechPadMs = (uint)speechPadMs;
            config.MaxSpeechSecs = maxSpeechSecs ?? 0f;
            config.Quiet = quiet ? 1 : 0;
            _threshold = threshold;
            Native.CheckError(Native.kjarni_vad_new(ref config, out _handle));
        }

        /// <summary>When anyone speaks in an audio file (WAV, MP3, FLAC, OGG and others).</summary>
        public SpeechDetection Detect(string path)
        {
            ThrowIfDisposed();
            var code = Native.kjarni_vad_detect_file(_handle, path, out var native);
            var result = SpeechDetection.Take(native);
            Native.CheckError(code);
            return result;
        }

        /// <summary>When anyone speaks in mono samples in -1..1 at any sample rate.</summary>
        public SpeechDetection Detect(float[] samples, int sampleRate)
        {
            ThrowIfDisposed();
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "sampleRate must be above 0");
            var code = Native.kjarni_vad_detect_audio(
                _handle, samples, (UIntPtr)samples.Length, (uint)sampleRate, out var native);
            var result = SpeechDetection.Take(native);
            Native.CheckError(code);
            return result;
        }

        /// <summary>A stream of mono audio at <paramref name="sampleRate"/>. It outlives the detector.</summary>
        public VoiceStream Stream(int sampleRate = 16000)
        {
            ThrowIfDisposed();
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "sampleRate must be above 0");
            Native.CheckError(Native.kjarni_vad_stream_new(_handle, (uint)sampleRate, out var stream));
            return new VoiceStream(stream, _threshold);
        }

        /// <summary>Releases the native model. Streams made from it keep working.</summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                if (_handle != IntPtr.Zero)
                {
                    Native.kjarni_vad_free(_handle);
                    _handle = IntPtr.Zero;
                }
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }

        /// <summary>Releases the native model if <see cref="Dispose"/> was not called.</summary>
        ~VoiceDetector()
        {
            Dispose();
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(VoiceDetector));
        }
    }

    /// <summary>
    /// Voice detection over a stream: push samples as they arrive, in any amounts, and get a
    /// probability of speech for every 32 ms.
    /// </summary>
    public class VoiceStream : IDisposable
    {
        private IntPtr _handle;
        private bool _disposed;
        private readonly float _threshold;

        internal VoiceStream(IntPtr handle, float threshold)
        {
            _handle = handle;
            _threshold = threshold;
        }

        /// <summary>The probabilities of the 32 ms frames these samples complete, often none.</summary>
        public float[] Push(float[] samples)
        {
            ThrowIfDisposed();
            var code = Native.kjarni_vad_stream_push(_handle, samples, (UIntPtr)samples.Length, out var native);
            return TakeFloats(code, native);
        }

        /// <summary>The last frames' probabilities, the final one padded with silence.</summary>
        public float[] Finish()
        {
            ThrowIfDisposed();
            var code = Native.kjarni_vad_stream_finish(_handle, out var native);
            return TakeFloats(code, native);
        }

        /// <summary>Whether a probability counts as speech, by the detector's threshold.</summary>
        public bool IsSpeech(float probability) => probability >= _threshold;

        private static float[] TakeFloats(KjarniErrorCode code, Native.KjarniFloatArray native)
        {
            float[] result;
            try
            {
                result = native.ToArray();
            }
            finally
            {
                Native.kjarni_float_array_free(native);
            }
            Native.CheckError(code);
            return result;
        }

        /// <summary>Releases the stream. The object cannot be used afterwards.</summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                if (_handle != IntPtr.Zero)
                {
                    Native.kjarni_vad_stream_free(_handle);
                    _handle = IntPtr.Zero;
                }
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }

        /// <summary>Releases the stream if <see cref="Dispose"/> was not called.</summary>
        ~VoiceStream()
        {
            Dispose();
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(VoiceStream));
        }
    }
}
