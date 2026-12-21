using System;
using System.Runtime.InteropServices;

namespace Kjarni
{
    /// <summary>
    /// Turns words into their pronunciation in IPA with a grapheme-to-phoneme model.
    /// Decoding is greedy, so the output is what transformers gives with one beam.
    /// </summary>
    /// <example>
    /// <code>
    /// using var pronouncer = new Pronouncer();
    /// Console.WriteLine(pronouncer.Pronounce("barbecued", "eng-us"));   // ˈbɑɹbɪkˌjud
    /// </code>
    /// </example>
    public class Pronouncer : IDisposable
    {
        private IntPtr _handle;
        private bool _disposed;

        /// <summary>
        /// Load a grapheme-to-phoneme model, downloading it on first use.
        /// </summary>
        /// <param name="model">Model name; the default is "byt5-g2p", CharsiuG2P's model for about 100 languages.</param>
        /// <param name="device">Compute device - "cpu" or "gpu".</param>
        /// <param name="cacheDir">Directory to cache downloaded models.</param>
        /// <param name="quiet">Suppress progress output.</param>
        /// <param name="modelPath">A local folder holding a ByT5 grapheme-to-phoneme model in the Hugging Face layout. Used instead of <paramref name="model"/> when given.</param>
        public Pronouncer(
            string? model = null,
            string device = "cpu",
            string? cacheDir = null,
            bool quiet = false,
            string? modelPath = null)
        {
            var config = Native.kjarni_pronouncer_config_default();
            config.Device = device == "gpu" ? KjarniDevice.Gpu : KjarniDevice.Cpu;
            config.Quiet = quiet ? 1 : 0;

            var modelPtr = Native.Utf8OrNull(model);
            var cacheDirPtr = Native.Utf8OrNull(cacheDir);
            var modelPathPtr = Native.Utf8OrNull(modelPath);
            try
            {
                config.ModelName = modelPtr;
                config.CacheDir = cacheDirPtr;
                config.ModelPath = modelPathPtr;
                Native.CheckError(Native.kjarni_pronouncer_new(ref config, out _handle));
            }
            finally
            {
                Marshal.FreeCoTaskMem(modelPtr);
                Marshal.FreeCoTaskMem(cacheDirPtr);
                Marshal.FreeCoTaskMem(modelPathPtr);
            }
        }

        /// <summary>
        /// The pronunciation of <paramref name="word"/> in IPA. <paramref name="language"/>
        /// is a CharsiuG2P language code such as "eng-us", "eng-uk", "ice" or "ger", with or
        /// without angle brackets; an empty one throws with <see cref="KjarniErrorCode.InvalidConfig"/>.
        /// </summary>
        public string Pronounce(string word, string language)
        {
            ThrowIfDisposed();
            Native.CheckError(Native.kjarni_pronouncer_pronounce(_handle, word, language, out var result));
            return Native.TakeString(result);
        }

        /// <summary>
        /// The pronunciation of each word, in order, all in <paramref name="language"/>. Each is
        /// the same as <see cref="Pronounce"/> gives for that word.
        /// </summary>
        public string[] PronounceBatch(string[] words, string language)
        {
            ThrowIfDisposed();
            if (words.Length == 0) return Array.Empty<string>();

            using var utf8 = new Utf8StringArray(words);
            Native.CheckError(Native.kjarni_pronouncer_pronounce_batch(
                _handle, utf8.Pointers, (UIntPtr)utf8.Length, language, out var array));
            try
            {
                var len = (int)array.Len;
                var output = new string[len];
                for (int i = 0; i < len; i++)
                {
                    var ptr = Marshal.ReadIntPtr(array.Strings, i * IntPtr.Size);
                    output[i] = Marshal.PtrToStringUTF8(ptr) ?? "";
                }
                return output;
            }
            finally
            {
                Native.kjarni_string_array_free(array);
            }
        }

        /// <summary>Releases the native model. The object cannot be used afterwards.</summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                if (_handle != IntPtr.Zero)
                {
                    Native.kjarni_pronouncer_free(_handle);
                    _handle = IntPtr.Zero;
                }
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }

        /// <summary>Releases the native model if <see cref="Dispose"/> was not called.</summary>
        ~Pronouncer()
        {
            Dispose();
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(Pronouncer));
        }
    }
}
