using System;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

namespace Kjarni
{
    /// <summary>
    /// How far a model download has got.
    /// </summary>
    /// <param name="File">The file arriving.</param>
    /// <param name="FileDone">Its bytes on disk, including any from an earlier, interrupted
    /// download.</param>
    /// <param name="FileTotal">Its size; 0 when the server does not say.</param>
    /// <param name="Done">Bytes this download has fetched so far, across all its files.
    /// Against <see cref="Models.DownloadBytes"/>, it fills a progress bar.</param>
    public record DownloadProgress(string File, long FileDone, long FileTotal, long Done);

    /// <summary>
    /// The model cache: what is downloaded, and downloads with progress, for an app that
    /// fetches its models on first run rather than inside a constructor.
    /// </summary>
    /// <example>
    /// <code>
    /// if (!Models.IsDownloaded("whisper-small"))
    ///     await Models.DownloadAsync("whisper-small",
    ///         new Progress&lt;DownloadProgress&gt;(p => bar.Value = p.Done * 100.0 / Models.DownloadBytes("whisper-small")),
    ///         cts.Token);
    /// </code>
    /// </example>
    public static class Models
    {
        /// <summary>The model <c>speakers: true</c> loads to tell speakers apart.</summary>
        public const string SpeakerModel = "nemotron-diarization";

        /// <summary>Whether the model <paramref name="name"/>, such as "whisper-small",
        /// is in the model cache.</summary>
        public static bool IsDownloaded(string name)
        {
            if (name is null) throw new ArgumentNullException(nameof(name));
            Native.CheckError(Native.kjarni_model_is_downloaded(name, out var downloaded));
            return downloaded != 0;
        }

        /// <summary>
        /// The model cache folder in use: the one <see cref="SetCacheDir"/> set, else
        /// <c>KJARNI_CACHE_DIR</c>, else the platform's cache folder.
        /// </summary>
        public static string CacheDir
        {
            get
            {
                Native.CheckError(Native.kjarni_models_cache_dir(out var dir));
                return Native.TakeString(dir);
            }
        }

        /// <summary>
        /// Makes <paramref name="dir"/> the model cache for this process, for models
        /// created afterwards; null goes back to <c>KJARNI_CACHE_DIR</c> and the platform
        /// default. Use this rather than <see cref="Environment.SetEnvironmentVariable(string, string)"/>,
        /// which on Linux and macOS does not reach native code.
        /// </summary>
        public static void SetCacheDir(string? dir) =>
            Native.CheckError(Native.kjarni_models_set_cache_dir(dir));

        /// <summary>
        /// Whether creating a model downloads it when it is missing (true, the default).
        /// Set to false and a constructor throws a <see cref="KjarniException"/> with
        /// <see cref="KjarniErrorCode.ModelNotDownloaded"/> at once, rather than fetching
        /// gigabytes with no progress shown: download first with <see cref="DownloadAsync"/>.
        /// </summary>
        public static bool AutoDownload
        {
            get => Native.kjarni_models_auto_download() != 0;
            set => Native.kjarni_models_set_auto_download(value ? 1 : 0);
        }

        /// <summary>The model's folder in the cache, whether or not it is there.</summary>
        public static string Folder(string name)
        {
            if (name is null) throw new ArgumentNullException(nameof(name));
            Native.CheckError(Native.kjarni_model_folder(name, out var folder));
            return Native.TakeString(folder);
        }

        /// <summary>The bytes in the model's folder, a partial download included;
        /// 0 when it has none.</summary>
        public static long BytesOnDisk(string name)
        {
            if (name is null) throw new ArgumentNullException(nameof(name));
            Native.CheckError(Native.kjarni_model_bytes_on_disk(name, out var bytes));
            return (long)bytes;
        }

        /// <summary>Whether the model's folder holds an interrupted download, which the
        /// next <see cref="Download"/> resumes.</summary>
        public static bool IsPartial(string name)
        {
            if (name is null) throw new ArgumentNullException(nameof(name));
            Native.CheckError(Native.kjarni_model_is_partial(name, out var partial));
            return partial != 0;
        }

        /// <summary>
        /// Deletes the model from the cache, a partial download included, and returns
        /// whether there was anything to delete. Throws a <see cref="KjarniException"/>
        /// with <see cref="KjarniErrorCode.ModelInUse"/> while the model is loaded in this
        /// process.
        /// </summary>
        public static bool Delete(string name)
        {
            if (name is null) throw new ArgumentNullException(nameof(name));
            Native.CheckError(Native.kjarni_model_delete(name, out var deleted));
            return deleted != 0;
        }

        /// <summary>
        /// Copies a model into the cache from <paramref name="folder"/>, such as one copied
        /// from another machine's cache, for a machine with no connection. The folder holds
        /// what a download leaves: config.json, the tokenizer, and model.safetensors or a
        /// sharded index with every shard. Replaces what the cache had. Throws with
        /// <see cref="KjarniErrorCode.InvalidConfig"/> when files are missing, and
        /// <see cref="KjarniErrorCode.ModelInUse"/> while the model is loaded.
        /// </summary>
        public static void Import(string name, string folder)
        {
            if (name is null) throw new ArgumentNullException(nameof(name));
            if (folder is null) throw new ArgumentNullException(nameof(folder));
            Native.CheckError(Native.kjarni_model_import(name, folder));
        }

        /// <summary>About how many bytes downloading <paramref name="name"/> fetches.</summary>
        public static long DownloadBytes(string name)
        {
            if (name is null) throw new ArgumentNullException(nameof(name));
            Native.CheckError(Native.kjarni_model_download_bytes(name, out var bytes));
            return (long)bytes;
        }

        /// <summary>
        /// Downloads <paramref name="name"/> into the model cache unless it is there,
        /// resuming an interrupted or cancelled download. <paramref name="onProgress"/> is
        /// told about every megabyte, on the calling thread. A cancel throws
        /// <see cref="OperationCanceledException"/> and keeps what arrived for the next
        /// download. An exception from <paramref name="onProgress"/> stops it and is
        /// rethrown.
        /// </summary>
        public static void Download(
            string name,
            Action<DownloadProgress>? onProgress = null,
            CancellationToken cancellationToken = default)
        {
            if (name is null) throw new ArgumentNullException(nameof(name));
            cancellationToken.ThrowIfCancellationRequested();
            using var token = new CancelToken();
            using var registration = cancellationToken.Register(token.Cancel);
            var state = onProgress is null ? null : new State(onProgress, token);
            var handle = state is null ? default : GCHandle.Alloc(state);
            try
            {
                var code = Native.kjarni_model_download(
                    name,
                    state is null ? null : Callback,
                    state is null ? IntPtr.Zero : GCHandle.ToIntPtr(handle),
                    token.Handle);
                if (state?.Error is { } error) ExceptionDispatchInfo.Capture(error).Throw();
                if (code == KjarniErrorCode.Cancelled) throw new OperationCanceledException(cancellationToken);
                Native.CheckError(code);
            }
            finally
            {
                if (handle.IsAllocated) handle.Free();
            }
        }

        /// <summary>
        /// <see cref="Download"/> on a thread-pool thread. A <see cref="Progress{T}"/> made
        /// on a UI thread reports back on that thread.
        /// </summary>
        public static Task DownloadAsync(
            string name,
            IProgress<DownloadProgress>? progress = null,
            CancellationToken cancellationToken = default) =>
            Task.Run(() => Download(name, progress is null ? null : progress.Report, cancellationToken),
                cancellationToken);

        private sealed class State
        {
            internal State(Action<DownloadProgress> handler, CancelToken token)
            {
                Handler = handler;
                Token = token;
            }

            internal Action<DownloadProgress> Handler { get; }
            internal CancelToken Token { get; }
            internal Exception? Error { get; set; }
        }

        // One delegate for every call, as for indexing progress: the handler travels in
        // user_data, so this works where native code may only be given static methods.
        private static readonly Native.KjarniDownloadProgressCallback Callback = OnProgress;

        [AOT.MonoPInvokeCallback(typeof(Native.KjarniDownloadProgressCallback))]
        private static void OnProgress(IntPtr file, ulong fileDone, ulong fileTotal, ulong done, IntPtr userData)
        {
            var state = (State)GCHandle.FromIntPtr(userData).Target!;
            if (state.Error != null) return;
            try
            {
                state.Handler(new DownloadProgress(
                    Marshal.PtrToStringUTF8(file) ?? "", (long)fileDone, (long)fileTotal, (long)done));
            }
            catch (Exception e)
            {
                state.Error = e;
                state.Token.Cancel();
            }
        }
    }
}
