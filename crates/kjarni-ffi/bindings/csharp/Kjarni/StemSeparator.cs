using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;

namespace Kjarni
{
    /// <summary>How thoroughly a song is covered with chunks.</summary>
    public enum StemQuality
    {
        /// <summary>The model's default (medium).</summary>
        Default = 0,
        /// <summary>One pass, each sample in two chunks.</summary>
        Medium = 1,
        /// <summary>Three passes, each sample in two chunks.</summary>
        High = 2,
        /// <summary>Three passes, each sample in four chunks: twice the time of high.</summary>
        Highest = 3,
    }

    /// <summary>One stem of a song: its name and its two channels.</summary>
    public sealed class Stem
    {
        /// <summary>"vocals", "drums", "bass" or "other".</summary>
        public string Name { get; }

        /// <summary>The left channel.</summary>
        public float[] Left { get; }

        /// <summary>The right channel.</summary>
        public float[] Right { get; }

        /// <summary>A stem from its name and channels of equal length.</summary>
        public Stem(string name, float[] left, float[] right)
        {
            if (left.Length != right.Length)
                throw new ArgumentException("left and right differ in length");
            Name = name;
            Left = left;
            Right = right;
        }
    }

    /// <summary>The stems of a song, each stereo and as long as the song.</summary>
    public sealed class Stems
    {
        /// <summary>vocals, drums, bass and other, in that order.</summary>
        public IReadOnlyList<Stem> All { get; }

        /// <summary>The song's sample rate, which the stems keep.</summary>
        public int SampleRate { get; }

        /// <summary>The song's length in seconds.</summary>
        public double DurationSecs => All.Count == 0 ? 0 : (double)All[0].Left.Length / SampleRate;

        /// <summary>The stem called <paramref name="name"/>.</summary>
        public Stem this[string name] =>
            All.FirstOrDefault(s => s.Name == name) ?? throw new KeyNotFoundException(name);

        /// <summary>Stems from a list and their sample rate.</summary>
        public Stems(IReadOnlyList<Stem> stems, int sampleRate)
        {
            All = stems;
            SampleRate = sampleRate;
        }

        /// <summary>
        /// Write each stem to <c>directory/name.wav</c>, 32-bit float stereo, creating the
        /// directory if it is missing; returns the paths.
        /// </summary>
        public IReadOnlyList<string> WriteWavs(string directory)
        {
            var handles = new List<GCHandle>();
            var names = new List<IntPtr>();
            var native = new Native.KjarniStem[All.Count];
            var array = GCHandle.Alloc(native, GCHandleType.Pinned);
            try
            {
                for (int i = 0; i < All.Count; i++)
                {
                    var l = GCHandle.Alloc(All[i].Left, GCHandleType.Pinned);
                    handles.Add(l);
                    var r = GCHandle.Alloc(All[i].Right, GCHandleType.Pinned);
                    handles.Add(r);
                    var name = Marshal.StringToCoTaskMemUTF8(All[i].Name);
                    names.Add(name);
                    native[i] = new Native.KjarniStem
                    {
                        Name = name,
                        Left = l.AddrOfPinnedObject(),
                        Right = r.AddrOfPinnedObject(),
                        Len = (UIntPtr)All[i].Left.Length,
                    };
                }
                var stems = new Native.KjarniStems
                {
                    Stems = array.AddrOfPinnedObject(),
                    Count = (UIntPtr)All.Count,
                    SampleRate = (uint)SampleRate,
                };
                Native.CheckError(Native.kjarni_stems_write_wavs(ref stems, directory));
            }
            finally
            {
                foreach (var h in handles) h.Free();
                foreach (var n in names) Marshal.FreeCoTaskMem(n);
                array.Free();
            }
            return All.Select(s => Path.Combine(directory, s.Name + ".wav")).ToArray();
        }

        internal static Stems Take(KjarniErrorCode code, Native.KjarniStems native)
        {
            Stems result;
            try
            {
                var list = new List<Stem>();
                var size = Marshal.SizeOf<Native.KjarniStem>();
                for (int i = 0; i < (int)native.Count; i++)
                {
                    var s = Marshal.PtrToStructure<Native.KjarniStem>(native.Stems + i * size);
                    var len = (int)s.Len;
                    var left = new float[len];
                    var right = new float[len];
                    if (len > 0)
                    {
                        Marshal.Copy(s.Left, left, 0, len);
                        Marshal.Copy(s.Right, right, 0, len);
                    }
                    list.Add(new Stem(Marshal.PtrToStringUTF8(s.Name) ?? "", left, right));
                }
                result = new Stems(list, (int)native.SampleRate);
            }
            finally
            {
                Native.kjarni_stems_result_free(native);
            }
            Native.CheckError(code);
            return result;
        }
    }

    /// <summary>
    /// Splits songs into vocals, drums, bass and other, with Meta's Stem Fission.
    /// </summary>
    /// <example>
    /// <code>
    /// using var separator = new StemSeparator();
    /// var song = separator.Separate("song.mp3");
    /// song.WriteWavs("stems"); // vocals.wav, drums.wav, bass.wav, other.wav
    /// </code>
    /// </example>
    public class StemSeparator : IDisposable
    {
        private IntPtr _handle;
        private bool _disposed;

        /// <summary>Load the model, downloading it (1.8 GB) on first use.</summary>
        /// <param name="quality">How thoroughly to cover the song; highest takes twice as long as high.</param>
        /// <param name="quiet">Suppress download progress.</param>
        public StemSeparator(StemQuality quality = StemQuality.Default, bool quiet = false)
        {
            var config = Native.kjarni_stems_config_default();
            config.Quality = (int)quality;
            config.Quiet = quiet ? 1 : 0;
            Native.CheckError(Native.kjarni_stems_new(ref config, out _handle));
        }

        /// <summary>
        /// The stems of an audio file (WAV, MP3, FLAC, OGG and others). <paramref name="progress"/>
        /// gets (chunks done, chunks) after each chunk; returning false cancels with an exception.
        /// </summary>
        public Stems Separate(string path, Func<int, int, bool>? progress = null)
        {
            ThrowIfDisposed();
            var callback = Callback(progress);
            var code = Native.kjarni_stems_separate_file(_handle, path, callback, IntPtr.Zero, out var native);
            GC.KeepAlive(callback);
            return Stems.Take(code, native);
        }

        /// <summary>
        /// The stems of samples in -1..1 at any sample rate: mono, or stereo with
        /// <paramref name="right"/> as long as <paramref name="left"/>.
        /// </summary>
        public Stems Separate(float[] left, int sampleRate, float[]? right = null,
            Func<int, int, bool>? progress = null)
        {
            ThrowIfDisposed();
            if (sampleRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sampleRate), "sampleRate must be above 0");
            if (right != null && right.Length != left.Length)
                throw new ArgumentException("left and right differ in length", nameof(right));
            var callback = Callback(progress);
            var code = Native.kjarni_stems_separate_audio(
                _handle, left, right, (UIntPtr)left.Length, (uint)sampleRate, callback, IntPtr.Zero, out var native);
            GC.KeepAlive(callback);
            return Stems.Take(code, native);
        }

        private static Native.KjarniStemsProgressCallback? Callback(Func<int, int, bool>? progress) =>
            progress == null ? null : (done, total, _) => progress((int)done, (int)total);

        /// <summary>Releases the native model.</summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                if (_handle != IntPtr.Zero)
                {
                    Native.kjarni_stems_free(_handle);
                    _handle = IntPtr.Zero;
                }
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }

        private void ThrowIfDisposed()
        {
            if (_disposed) throw new ObjectDisposedException(nameof(StemSeparator));
        }
    }
}
