using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

namespace Kjarni
{
    /// <summary>
    /// The author of a turn in a conversation history.
    /// </summary>
    /// <remarks>
    /// The numeric values are part of the native ABI and must not be reordered.
    /// Deliberately not named <c>ChatRole</c>: consumers of this library routinely
    /// have <c>using Microsoft.Extensions.AI;</c> in scope, which defines its own
    /// <c>ChatRole</c>, and an ambiguous reference there would be a compile error
    /// in exactly the integration this type exists to support.
    /// </remarks>
    public enum ChatTurnRole
    {
        /// <summary>System prompt. Resets the history and replaces any earlier system prompt.</summary>
        System = 0,
        /// <summary>A message from the user.</summary>
        User = 1,
        /// <summary>A message previously produced by the model.</summary>
        Assistant = 2,
    }

    /// <summary>
    /// One turn of a conversation, for callers that own the transcript themselves.
    /// </summary>
    public readonly struct ChatTurn
    {
        /// <summary>Who produced this turn.</summary>
        public ChatTurnRole Role { get; }

        /// <summary>The turn's text.</summary>
        public string Content { get; }

        /// <summary>Creates a turn.</summary>
        public ChatTurn(ChatTurnRole role, string content)
        {
            Role = role;
            Content = content ?? throw new ArgumentNullException(nameof(content));
        }

        /// <summary>Creates a system turn.</summary>
        public static ChatTurn System(string content) => new ChatTurn(ChatTurnRole.System, content);

        /// <summary>Creates a user turn.</summary>
        public static ChatTurn User(string content) => new ChatTurn(ChatTurnRole.User, content);

        /// <summary>Creates an assistant turn.</summary>
        public static ChatTurn Assistant(string content) => new ChatTurn(ChatTurnRole.Assistant, content);
    }

    /// <summary>Preset sampling defaults for a <see cref="Chat"/>.</summary>
    public enum ChatMode
    {
        /// <summary>Temperature 0.7, up to 512 new tokens.</summary>
        Default = 0,
        /// <summary>Temperature 0.9, up to 1024 new tokens.</summary>
        Creative = 1,
        /// <summary>Temperature 0.3, up to 2048 new tokens, for step-by-step answers.</summary>
        Reasoning = 2,
    }

    /// <summary>
    /// Generation parameters for decoder models.
    /// Use -1 sentinel values to keep model defaults.
    /// </summary>
    public struct GenerationConfig
    {
        /// <summary>Sampling temperature; higher is more random. -1 keeps the default.</summary>
        public float Temperature;
        /// <summary>Sample only from the k most likely tokens. -1 keeps the default.</summary>
        public int TopK;
        /// <summary>Nucleus sampling: sample from the smallest set of tokens whose probability sums to p. -1 keeps the default.</summary>
        public float TopP;
        /// <summary>Drop tokens less likely than this fraction of the most likely token. -1 keeps the default.</summary>
        public float MinP;
        /// <summary>Penalty above 1 for repeating earlier tokens; 1 disables it. -1 keeps the default.</summary>
        public float RepetitionPenalty;
        /// <summary>Maximum number of tokens to generate. -1 keeps the default.</summary>
        public int MaxNewTokens;
        /// <summary>1 samples, 0 decodes greedily (always the most likely token), -1 keeps the default.</summary>
        public int DoSample;
        /// <summary>
        /// Seeds the sampler, so the same seed, prompt, model and device give the same tokens.
        /// Null, the default, draws a fresh seed for every reply.
        /// </summary>
        public long? Seed;
        /// <summary>
        /// Holds the reply to a format: <see cref="OutputFormat.Json"/>,
        /// <see cref="OutputFormat.JsonSchema"/> or <see cref="OutputFormat.Lark"/>.
        /// Null, the default, leaves it free.
        /// </summary>
        public OutputFormat? Output;

        /// <summary>All model defaults.</summary>
        public static GenerationConfig Default() => new GenerationConfig
        {
            Temperature = -1.0f,
            TopK = -1,
            TopP = -1.0f,
            MinP = -1.0f,
            RepetitionPenalty = -1.0f,
            MaxNewTokens = -1,
            DoSample = -1,
        };

        /// <summary>Greedy decoding (deterministic).</summary>
        public static GenerationConfig Greedy() => new GenerationConfig
        {
            Temperature = 0.0f,
            TopK = -1,
            TopP = -1.0f,
            MinP = -1.0f,
            RepetitionPenalty = -1.0f,
            MaxNewTokens = -1,
            DoSample = 0,
        };

        /// <summary>Creative generation.</summary>
        public static GenerationConfig Creative() => new GenerationConfig
        {
            Temperature = 0.9f,
            TopK = 50,
            TopP = 0.95f,
            MinP = -1.0f,
            RepetitionPenalty = -1.0f,
            MaxNewTokens = -1,
            DoSample = 1,
        };
    }

    /// <summary>
    /// What a reply is held to, for <see cref="GenerationConfig.Output"/>. Tokens that cannot
    /// continue it are never chosen.
    /// </summary>
    /// <remarks>
    /// A model that reasons in a <c>&lt;think&gt;</c> block first does so freely, and the reply is
    /// held from where the block closes; a grammar applies from the start. The reply can still be
    /// cut short by <see cref="GenerationConfig.MaxNewTokens"/>.
    /// </remarks>
    public sealed class OutputFormat
    {
        internal int Kind { get; }
        internal string? Spec { get; }

        private OutputFormat(int kind, string? spec)
        {
            Kind = kind;
            Spec = spec;
        }

        /// <summary>Any JSON object.</summary>
        public static OutputFormat Json { get; } = new OutputFormat(1, null);

        /// <summary>
        /// JSON valid under a JSON Schema, given as JSON text. Generating with an invalid schema
        /// throws a <see cref="KjarniException"/> that says why.
        /// </summary>
        public static OutputFormat JsonSchema(string schema)
            => new OutputFormat(2, schema ?? throw new ArgumentNullException(nameof(schema)));

        /// <summary>
        /// A grammar in llguidance's Lark dialect, such as <c>start: "yes" | "no"</c>.
        /// </summary>
        public static OutputFormat Lark(string grammar)
            => new OutputFormat(3, grammar ?? throw new ArgumentNullException(nameof(grammar)));
    }

    /// <summary>
    /// A <see cref="GenerationConfig"/> as native code takes it, with its strings for the
    /// duration of one call.
    /// </summary>
    internal sealed class NativeGeneration : IDisposable
    {
        internal Native.KjarniGenerationConfig Config;

        internal NativeGeneration(GenerationConfig config)
        {
            Config = Chat.ToNativeConfig(config);
            if (config.Output is OutputFormat output)
            {
                Config.OutputFormat = output.Kind;
                if (output.Spec != null)
                    Config.OutputSpec = Marshal.StringToCoTaskMemUTF8(output.Spec);
            }
        }

        public void Dispose()
        {
            if (Config.OutputSpec != IntPtr.Zero)
            {
                Marshal.FreeCoTaskMem(Config.OutputSpec);
                Config.OutputSpec = IntPtr.Zero;
            }
        }
    }

    /// <summary>
    /// The one callback native code is ever given for streamed tokens.
    /// </summary>
    /// <remarks>
    /// IL2CPP can only hand native code a delegate to a static method, so a lambda
    /// capturing the caller's handler throws there. Instead the handler travels as a
    /// <see cref="GCHandle"/> in <c>user_data</c> and this method recovers it. The
    /// static field keeps the delegate itself alive for the life of the process.
    /// </remarks>
    internal static class TokenStream
    {
        internal static readonly Native.KjarniStreamCallback Callback = OnToken;

        [AOT.MonoPInvokeCallback(typeof(Native.KjarniStreamCallback))]
        private static bool OnToken(IntPtr textPtr, IntPtr userData)
        {
            var onToken = (Func<string, bool>)GCHandle.FromIntPtr(userData).Target!;
            return onToken(Marshal.PtrToStringUTF8(textPtr) ?? "");
        }
    }

    /// <summary>
    /// High-level chat interface for conversational AI using local decoder models.
    /// </summary>
    public class Chat : IDisposable
    {
        private IntPtr _handle;
        private bool _disposed;

        /// <summary>
        /// Create a new Chat instance.
        /// </summary>
        /// <param name="model">Model name, e.g. "llama3.2-1b-instruct", "qwen2-0.5b-instruct"</param>
        /// <param name="systemPrompt">Optional system prompt</param>
        /// <param name="mode">Chat mode (Default, Creative, Reasoning)</param>
        /// <param name="quiet">Suppress loading output</param>
        /// <param name="device">Device: "cpu" or "gpu"</param>
        /// <param name="quantized">Load the 4-bit GGUF weights instead of full precision:
        /// a fraction of the memory and several times faster to generate on a CPU.</param>
        /// <param name="modelPath">A local model folder, such as one downloaded from the Hugging Face Hub,
        /// used instead of <paramref name="model"/>. The conversation is formatted with the chat
        /// template in the folder's tokenizer files.</param>
        /// <param name="cpuMoe">With the GPU, keep a mixture of experts' routed experts in RAM and
        /// run them on the CPU, with everything else on the GPU: a far smaller card fits.</param>
        /// <param name="nCpuMoe">With the GPU, keep the routed experts of the first N layers in RAM
        /// and the rest on the GPU, for a mixture of experts that almost fits. 0 = none;
        /// <paramref name="cpuMoe"/> takes precedence.</param>
        /// <param name="cpuEmbeddings">With the GPU, keep the token embedding table in RAM and look
        /// tokens up on the CPU. Qwen 3.5 models for now.</param>
        /// <param name="fallback">With the GPU, when the model would not fit in free VRAM, load its
        /// GGUF on the GPU instead, and if that would not fit either, run on the CPU. A build named in
        /// the model name (<c>-full</c>, <c>-gguf</c>) is kept and only the device changes.
        /// <see cref="WeightsName"/>, <see cref="OnGpu"/> and <see cref="FallbackReason"/> say what
        /// was chosen.</param>
        /// <param name="freeMemory">Free VRAM in bytes for <paramref name="fallback"/> to decide by;
        /// 0 asks <c>nvidia-smi</c>. When neither is known the model loads as asked.</param>
        public Chat(string? model, string? systemPrompt = null, ChatMode mode = ChatMode.Default,
                     bool quiet = false, string? device = null, bool quantized = false,
                     string? modelPath = null, bool cpuMoe = false, int nCpuMoe = 0,
                     bool cpuEmbeddings = false, bool fallback = false, long freeMemory = 0)
        {
            if (model == null && modelPath == null)
                throw new ArgumentException("Chat needs a model name or a modelPath");

            var config = Native.kjarni_chat_config_default();
            config.Device = device == "gpu" ? KjarniDevice.Gpu : KjarniDevice.Cpu;
            config.Mode = (int)mode;
            config.Quiet = quiet ? 1 : 0;
            config.Quantized = quantized ? 1 : 0;
            config.CpuMoe = cpuMoe ? 1 : 0;
            config.NCpuMoe = nCpuMoe;
            config.CpuEmbeddings = cpuEmbeddings ? 1 : 0;

            IntPtr modelPtr = IntPtr.Zero;
            IntPtr modelPathPtr = IntPtr.Zero;
            IntPtr systemPtr = IntPtr.Zero;
            try
            {
                if (model != null)
                {
                    modelPtr = Marshal.StringToCoTaskMemUTF8(model);
                    config.ModelName = modelPtr;
                }
                if (modelPath != null)
                {
                    modelPathPtr = Marshal.StringToCoTaskMemUTF8(modelPath);
                    config.ModelPath = modelPathPtr;
                }
                if (systemPrompt != null)
                {
                    systemPtr = Marshal.StringToCoTaskMemUTF8(systemPrompt);
                    config.SystemPrompt = systemPtr;
                }
                Native.CheckError(fallback
                    ? Native.kjarni_chat_new_fitted(ref config, (ulong)Math.Max(0, freeMemory), out _handle)
                    : Native.kjarni_chat_new(ref config, out _handle));
            }
            finally
            {
                if (modelPtr != IntPtr.Zero) Marshal.FreeCoTaskMem(modelPtr);
                if (modelPathPtr != IntPtr.Zero) Marshal.FreeCoTaskMem(modelPathPtr);
                if (systemPtr != IntPtr.Zero) Marshal.FreeCoTaskMem(systemPtr);
            }
        }

        /// <summary>The constructor without the fallback options, for programs built against it.</summary>
        [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
        public Chat(string? model, string? systemPrompt, ChatMode mode, bool quiet, string? device,
                     bool quantized, string? modelPath, bool cpuMoe, int nCpuMoe, bool cpuEmbeddings)
            : this(model, systemPrompt, mode, quiet, device, quantized, modelPath, cpuMoe, nCpuMoe,
                   cpuEmbeddings, false, 0)
        {
        }

        /// <summary>The constructor without the placement options, for programs built against it.</summary>
        [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
        public Chat(string? model, string? systemPrompt, ChatMode mode, bool quiet, string? device,
                     bool quantized, string? modelPath)
            : this(model, systemPrompt, mode, quiet, device, quantized, modelPath, false, 0, false, false, 0)
        {
        }

        /// <summary>
        /// Send a message and get the full response (blocking).
        /// </summary>
        public string Send(string message)
        {
            ThrowIfDisposed();
            Native.CheckError(Native.kjarni_chat_send(
                _handle, message, IntPtr.Zero, out var resultPtr));
            return ConsumeString(resultPtr);
        }

        /// <summary>
        /// Send a message with custom generation config.
        /// </summary>
        public string Send(string message, GenerationConfig config)
        {
            ThrowIfDisposed();
            using var native = new NativeGeneration(config);
            Native.CheckError(Native.kjarni_chat_send_config(
                _handle, message, ref native.Config, out var resultPtr));
            return ConsumeString(resultPtr);
        }

        /// <summary>
        /// Stream a response token by token.
        /// Return false from the callback to stop generation.
        /// </summary>
        public void Stream(string message, Func<string, bool> onToken)
        {
            ThrowIfDisposed();
            var onTokenHandle = GCHandle.Alloc(onToken);
            try
            {
                Native.CheckError(Native.kjarni_chat_stream(
                    _handle, message, IntPtr.Zero,
                    TokenStream.Callback, GCHandle.ToIntPtr(onTokenHandle), IntPtr.Zero));
            }
            finally
            {
                onTokenHandle.Free();
            }
        }

        /// <summary>
        /// Stream with custom generation config.
        /// </summary>
        public void Stream(string message, GenerationConfig config, Func<string, bool> onToken)
        {
            ThrowIfDisposed();
            using var native = new NativeGeneration(config);
            var onTokenHandle = GCHandle.Alloc(onToken);
            try
            {
                Native.CheckError(Native.kjarni_chat_stream_config(
                    _handle, message, ref native.Config,
                    TokenStream.Callback, GCHandle.ToIntPtr(onTokenHandle), IntPtr.Zero));
            }
            finally
            {
                onTokenHandle.Free();
            }
        }

        /// <summary>
        /// Create a stateful conversation that maintains history.
        /// </summary>
        /// <summary>
        /// Send a message with an explicit conversation history, without mutating any
        /// state held by this <see cref="Chat"/>.
        /// </summary>
        /// <remarks>
        /// <para>
        /// <see cref="ChatConversation"/> keeps history natively and is the better choice
        /// when you own the conversation. This overload exists for the opposite case: a
        /// caller that owns the transcript itself and replays it on every turn, which is
        /// how <c>IChatClient</c> and most stateless server-side chat APIs work.
        /// </para>
        /// <para>
        /// A <see cref="ChatTurnRole.System"/> turn resets the history and supplies the
        /// system prompt, overriding the one given to the constructor. Only the last
        /// system turn takes effect, matching the native behaviour.
        /// </para>
        /// </remarks>
        /// <param name="history">Prior turns, oldest first. May be empty.</param>
        /// <param name="message">The new user message to respond to.</param>
        public string SendWithHistory(IEnumerable<ChatTurn> history, string message)
            => SendWithHistory(history, message, null);

        /// <summary>
        /// Send a message with an explicit conversation history and generation config.
        /// </summary>
        public string SendWithHistory(IEnumerable<ChatTurn> history, string message, GenerationConfig? config)
        {
            ThrowIfDisposed();
            if (message == null) throw new ArgumentNullException(nameof(message));

            var turns = Materialize(history);
            var pins = new HistoryPins(turns);
            try
            {
                KjarniErrorCode code;
                IntPtr resultPtr;
                if (config.HasValue)
                {
                    using var native = new NativeGeneration(config.Value);
                    code = Native.kjarni_chat_send_with_history_config(
                        _handle, pins.Roles, pins.Contents, (UIntPtr)turns.Count,
                        message, ref native.Config, out resultPtr);
                }
                else
                {
                    code = Native.kjarni_chat_send_with_history(
                        _handle, pins.Roles, pins.Contents, (UIntPtr)turns.Count,
                        message, IntPtr.Zero, out resultPtr);
                }

                Native.CheckError(code);
                return ConsumeString(resultPtr);
            }
            finally
            {
                pins.Dispose();
            }
        }

        /// <summary>
        /// Stream a response to <paramref name="message"/> given an explicit history.
        /// Return <see langword="false"/> from <paramref name="onToken"/> to stop.
        /// </summary>
        public void StreamWithHistory(IEnumerable<ChatTurn> history, string message, Func<string, bool> onToken)
            => StreamWithHistory(history, message, null, onToken);

        /// <summary>
        /// Stream a response with an explicit history and generation config.
        /// </summary>
        public void StreamWithHistory(
            IEnumerable<ChatTurn> history, string message, GenerationConfig? config, Func<string, bool> onToken)
        {
            ThrowIfDisposed();
            if (message == null) throw new ArgumentNullException(nameof(message));
            if (onToken == null) throw new ArgumentNullException(nameof(onToken));

            var turns = Materialize(history);
            var pins = new HistoryPins(turns);

            var onTokenHandle = GCHandle.Alloc(onToken);
            try
            {
                KjarniErrorCode code;
                if (config.HasValue)
                {
                    using var native = new NativeGeneration(config.Value);
                    code = Native.kjarni_chat_stream_with_history_config(
                        _handle, pins.Roles, pins.Contents, (UIntPtr)turns.Count,
                        message, ref native.Config, TokenStream.Callback, GCHandle.ToIntPtr(onTokenHandle), IntPtr.Zero);
                }
                else
                {
                    code = Native.kjarni_chat_stream_with_history(
                        _handle, pins.Roles, pins.Contents, (UIntPtr)turns.Count,
                        message, IntPtr.Zero, TokenStream.Callback, GCHandle.ToIntPtr(onTokenHandle), IntPtr.Zero);
                }

                Native.CheckError(code);
            }
            finally
            {
                onTokenHandle.Free();
                pins.Dispose();
            }
        }

        private static List<ChatTurn> Materialize(IEnumerable<ChatTurn> history)
        {
            if (history == null) return new List<ChatTurn>();
            return history is List<ChatTurn> list ? list : new List<ChatTurn>(history);
        }

        /// <summary>
        /// Holds the unmanaged UTF-8 copies of a history for the duration of one call.
        /// The native side only borrows them, so they must outlive the call and are
        /// always freed, including when generation throws.
        /// </summary>
        private sealed class HistoryPins : IDisposable
        {
            public readonly int[]? Roles;
            public readonly IntPtr[]? Contents;

            public HistoryPins(List<ChatTurn> turns)
            {
                if (turns.Count == 0) return;

                Roles = new int[turns.Count];
                Contents = new IntPtr[turns.Count];
                for (int i = 0; i < turns.Count; i++)
                {
                    Roles[i] = (int)turns[i].Role;
                    Contents[i] = Marshal.StringToCoTaskMemUTF8(turns[i].Content ?? "");
                }
            }

            public void Dispose()
            {
                if (Contents == null) return;
                for (int i = 0; i < Contents.Length; i++)
                {
                    if (Contents[i] != IntPtr.Zero)
                    {
                        Marshal.FreeCoTaskMem(Contents[i]);
                        Contents[i] = IntPtr.Zero;
                    }
                }
            }
        }

        /// <summary>
        /// Starts a conversation whose history the engine keeps between messages.
        /// </summary>
        public ChatConversation Conversation()
        {
            ThrowIfDisposed();
            return new ChatConversation(this);
        }

        /// <summary>Get the model name.</summary>
        public string ModelName
        {
            get
            {
                ThrowIfDisposed();
                var needed = (int)Native.kjarni_chat_model_name(_handle, IntPtr.Zero, UIntPtr.Zero);
                if (needed == 0) return "";
                var buf = Marshal.AllocHGlobal(needed + 1);
                try
                {
                    Native.kjarni_chat_model_name(_handle, buf, (UIntPtr)(needed + 1));
                    return Marshal.PtrToStringUTF8(buf) ?? "";
                }
                finally
                {
                    Marshal.FreeHGlobal(buf);
                }
            }
        }

        /// <summary>
        /// The name that loads exactly the weights this chat runs, such as <c>qwen3.5-4b-gguf</c>
        /// or <c>qwen3.5-4b-full</c>; for a model loaded by path, its folder or file name.
        /// </summary>
        public string WeightsName
        {
            get
            {
                ThrowIfDisposed();
                return ReadText(Native.kjarni_chat_weights_name);
            }
        }

        /// <summary>
        /// The precision of the weights on disk: a GGUF's quantisation, such as <c>Q4_K_M</c>, or
        /// the original weights' type, such as <c>BF16</c>; empty when unknown.
        /// </summary>
        public string WeightsPrecision
        {
            get
            {
                ThrowIfDisposed();
                return ReadText(Native.kjarni_chat_weights_precision);
            }
        }

        /// <summary>Whether this chat runs a GGUF rather than the original weights.</summary>
        public bool IsGguf
        {
            get
            {
                ThrowIfDisposed();
                return Native.kjarni_chat_weights_is_gguf(_handle) != 0;
            }
        }

        /// <summary>
        /// Why this chat runs other weights or another device than asked for, when it was made with
        /// <c>fallback</c> and fell back; empty otherwise.
        /// </summary>
        public string FallbackReason
        {
            get
            {
                ThrowIfDisposed();
                return ReadText(Native.kjarni_chat_fallback_reason);
            }
        }

        /// <summary>Whether this chat runs on the GPU.</summary>
        public bool OnGpu
        {
            get
            {
                ThrowIfDisposed();
                return Native.kjarni_chat_on_gpu(_handle) != 0;
            }
        }

        private string ReadText(Func<IntPtr, IntPtr, UIntPtr, UIntPtr> read)
        {
            var needed = (int)read(_handle, IntPtr.Zero, UIntPtr.Zero);
            var buf = Marshal.AllocHGlobal(needed + 1);
            try
            {
                read(_handle, buf, (UIntPtr)(needed + 1));
                return Marshal.PtrToStringUTF8(buf) ?? "";
            }
            finally
            {
                Marshal.FreeHGlobal(buf);
            }
        }

        /// <summary>Get the context window size.</summary>
        public int ContextSize
        {
            get
            {
                ThrowIfDisposed();
                return (int)Native.kjarni_chat_context_size(_handle);
            }
        }

        /// <summary>
        /// How many tokens <paramref name="text"/> takes for this model, as a prompt is encoded for
        /// generation: for fitting text into <see cref="ContextSize"/>, such as a long transcript cut
        /// into parts that fit.
        /// </summary>
        public int CountTokens(string text)
        {
            ThrowIfDisposed();
            Native.CheckError(Native.kjarni_chat_count_tokens(_handle, text, out var count));
            return (int)count;
        }

        internal IntPtr Handle => _handle;

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(Chat));
        }

        /// <summary>Releases the native model. The object cannot be used afterwards.</summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                _disposed = true;
                if (_handle != IntPtr.Zero)
                {
                    Native.kjarni_chat_free(_handle);
                    _handle = IntPtr.Zero;
                }
            }
        }

        // Helpers

        private static string ConsumeString(IntPtr ptr)
        {
            try
            {
                return ptr != IntPtr.Zero ? Marshal.PtrToStringUTF8(ptr) ?? "" : "";
            }
            finally
            {
                if (ptr != IntPtr.Zero)
                    Native.kjarni_string_free(ptr);
            }
        }

        internal static Native.KjarniGenerationConfig ToNativeConfig(GenerationConfig config)
        {
            return new Native.KjarniGenerationConfig
            {
                Temperature = config.Temperature,
                TopK = config.TopK,
                TopP = config.TopP,
                MinP = config.MinP,
                RepetitionPenalty = config.RepetitionPenalty,
                MaxNewTokens = config.MaxNewTokens,
                DoSample = config.DoSample,
                Seed = config.Seed is long seed && seed >= 0 ? seed : -1,
            };
        }
    }

    /// <summary>
    /// Stateful conversation that maintains chat history automatically.
    /// The parent Chat must outlive this object.
    /// </summary>
    public class ChatConversation : IDisposable
    {
        private IntPtr _handle;
        private readonly Chat _chat;
        private bool _disposed;

        internal ChatConversation(Chat chat)
        {
            _chat = chat;
            Native.CheckError(Native.kjarni_chat_conversation_new(chat.Handle, out _handle));
        }

        /// <summary>
        /// Send a message and get the response. Both are added to history.
        /// </summary>
        public string Send(string message)
        {
            ThrowIfDisposed();
            Native.CheckError(Native.kjarni_chat_conversation_send(
                _handle, message, IntPtr.Zero, out var resultPtr));
            return ConsumeString(resultPtr);
        }

        /// <summary>
        /// Send with custom generation config.
        /// </summary>
        public string Send(string message, GenerationConfig config)
        {
            ThrowIfDisposed();
            using var native = new NativeGeneration(config);
            Native.CheckError(Native.kjarni_chat_conversation_send_config(
                _handle, message, ref native.Config, out var resultPtr));
            return ConsumeString(resultPtr);
        }

        /// <summary>
        /// Stream a response. Message and full response are added to history.
        /// </summary>
        public void Stream(string message, Func<string, bool> onToken)
        {
            ThrowIfDisposed();
            var onTokenHandle = GCHandle.Alloc(onToken);
            try
            {
                Native.CheckError(Native.kjarni_chat_conversation_stream(
                    _handle, message, IntPtr.Zero,
                    TokenStream.Callback, GCHandle.ToIntPtr(onTokenHandle), IntPtr.Zero));
            }
            finally
            {
                onTokenHandle.Free();
            }
        }

        /// <summary>Number of messages in history.</summary>
        public int Length
        {
            get
            {
                ThrowIfDisposed();
                return (int)Native.kjarni_chat_conversation_len(_handle);
            }
        }

        /// <summary>Clear conversation history.</summary>
        public void Clear(bool keepSystem = true)
        {
            ThrowIfDisposed();
            Native.kjarni_chat_conversation_clear(_handle, keepSystem ? 1 : 0);
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(ChatConversation));
        }

        /// <summary>Releases the conversation and its history. The object cannot be used afterwards.</summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                _disposed = true;
                if (_handle != IntPtr.Zero)
                {
                    Native.kjarni_chat_conversation_free(_handle);
                    _handle = IntPtr.Zero;
                }
            }
        }

        private static string ConsumeString(IntPtr ptr)
        {
            try
            {
                return ptr != IntPtr.Zero ? Marshal.PtrToStringUTF8(ptr) ?? "" : "";
            }
            finally
            {
                if (ptr != IntPtr.Zero)
                    Native.kjarni_string_free(ptr);
            }
        }
    }
}