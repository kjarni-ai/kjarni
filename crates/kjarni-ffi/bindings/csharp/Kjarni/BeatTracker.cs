using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;

namespace Kjarni
{
    /// <summary>The beats and bar starts of a recording.</summary>
    public sealed class BeatTrack
    {
        /// <summary>Beat times in seconds, in order.</summary>
        public IReadOnlyList<double> Beats { get; }

        /// <summary>The first beat of each bar, in seconds; each is also a beat.</summary>
        public IReadOnlyList<double> Downbeats { get; }

        /// <summary>The recording's length in seconds.</summary>
        public double DurationSecs { get; }

        /// <summary>Beats a minute, from the median gap between beats; null with fewer than two beats.</summary>
        public double? TempoBpm
        {
            get
            {
                if (Beats.Count < 2) return null;
                var gaps = Beats.Zip(Beats.Skip(1), (a, b) => b - a).OrderBy(g => g).ToArray();
                var mid = gaps.Length / 2;
                var median = gaps.Length % 2 == 0 ? (gaps[mid - 1] + gaps[mid]) / 2 : gaps[mid];
                return 60.0 / median;
            }
        }

        internal BeatTrack(double[] beats, double[] downbeats, double durationSecs)
        {
            Beats = beats;
            Downbeats = downbeats;
            DurationSecs = durationSecs;
        }

        internal static BeatTrack Take(KjarniErrorCode code, Native.KjarniBeatTrack native)
        {
            BeatTrack result;
            try
            {
                result = new BeatTrack(
                    Copy(native.Beats, (int)native.BeatsLen),
                    Copy(native.Downbeats, (int)native.DownbeatsLen),
                    native.DurationSecs);
            }
            finally
            {
                Native.kjarni_beat_track_free(native);
            }
            Native.CheckError(code);
            return result;
        }

        private static double[] Copy(IntPtr p, int len)
        {
            var a = new double[len];
            if (len > 0) Marshal.Copy(p, a, 0, len);
            return a;
        }
    }

    /// <summary>A beat and a downbeat logit for every 20 ms frame: above 0 is likelier than not.</summary>
    public sealed class BeatFrames
    {
        /// <summary>Beat logits, one per frame.</summary>
        public float[] Beat { get; }

        /// <summary>Downbeat logits, one per frame.</summary>
        public float[] Downbeat { get; }

        internal BeatFrames(float[] beat, float[] downbeat)
        {
            Beat = beat;
            Downbeat = downbeat;
        }
    }

    /// <summary>
    /// Where the beats and bar starts are in a recording of music, with Beat This!.
    /// </summary>
    /// <example>
    /// <code>
    /// using var tracker = new BeatTracker();
    /// var song = tracker.Track("song.mp3");
    /// Console.WriteLine($"{song.TempoBpm:F0} bpm, {song.Downbeats.Count} bars");
    /// </code>
    /// </example>
    public class BeatTracker : IDisposable
    {
        private IntPtr _handle;
        private bool _disposed;

        /// <summary>Load the model, downloading it on first use.</summary>
        /// <param name="small">The small model (8 MB) instead of the full one (78 MB): faster, a little less accurate.</param>
        /// <param name="quiet">Suppress download progress.</param>
        public BeatTracker(bool small = false, bool quiet = false)
        {
            var config = Native.kjarni_beats_config_default();
            config.Small = small ? 1 : 0;
            config.Quiet = quiet ? 1 : 0;
            Native.CheckError(Native.kjarni_beats_new(ref config, out _handle));
        }

        /// <summary>The beats of an audio file (WAV, MP3, FLAC, OGG and others).</summary>
        public BeatTrack Track(string path)
        {
            ThrowIfDisposed();
            var code = Native.kjarni_beats_track_file(_handle, path, out var native);
            return BeatTrack.Take(code, native);
        }

        /// <summary>The beats of mono samples in -1..1 at any sample rate.</summary>
        public BeatTrack Track(float[] samples, int sampleRate)
        {
            ThrowIfDisposed();
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "sampleRate must be above 0");
            var code = Native.kjarni_beats_track_audio(
                _handle, samples, (UIntPtr)samples.Length, (uint)sampleRate, out var native);
            return BeatTrack.Take(code, native);
        }

        /// <summary>The beat and downbeat logits of mono samples at any sample rate.</summary>
        public BeatFrames Frames(float[] samples, int sampleRate)
        {
            ThrowIfDisposed();
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "sampleRate must be above 0");
            var code = Native.kjarni_beats_frames_audio(
                _handle, samples, (UIntPtr)samples.Length, (uint)sampleRate, out var native);
            BeatFrames result;
            try
            {
                var len = (int)native.Len;
                var beat = new float[len];
                var downbeat = new float[len];
                if (len > 0)
                {
                    Marshal.Copy(native.Beat, beat, 0, len);
                    Marshal.Copy(native.Downbeat, downbeat, 0, len);
                }
                result = new BeatFrames(beat, downbeat);
            }
            finally
            {
                Native.kjarni_beat_frames_free(native);
            }
            Native.CheckError(code);
            return result;
        }

        /// <summary>Releases the native model.</summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                if (_handle != IntPtr.Zero)
                {
                    Native.kjarni_beats_free(_handle);
                    _handle = IntPtr.Zero;
                }
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }

        /// <summary>Releases the native model if <see cref="Dispose"/> was not called.</summary>
        ~BeatTracker()
        {
            Dispose();
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(BeatTracker));
        }
    }
}
