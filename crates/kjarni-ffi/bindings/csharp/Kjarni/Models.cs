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
