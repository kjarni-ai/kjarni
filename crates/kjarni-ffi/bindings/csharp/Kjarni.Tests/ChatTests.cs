using System;
using Xunit;

namespace Kjarni.Tests
{
    public class ChatTests
    {
        [Fact]
        public void ThePlacementFieldsSitWhereTheCStructHasThem()
        {
            Assert.Equal(64, System.Runtime.InteropServices.Marshal.SizeOf<Native.KjarniChatConfig>());
            Assert.Equal(52, (int)System.Runtime.InteropServices.Marshal.OffsetOf<Native.KjarniChatConfig>("CpuMoe"));
            Assert.Equal(56, (int)System.Runtime.InteropServices.Marshal.OffsetOf<Native.KjarniChatConfig>("NCpuMoe"));
            Assert.Equal(60, (int)System.Runtime.InteropServices.Marshal.OffsetOf<Native.KjarniChatConfig>("CpuEmbeddings"));
            var config = Native.kjarni_chat_config_default();
            Assert.Equal(0, config.CpuMoe);
            Assert.Equal(0, config.NCpuMoe);
            Assert.Equal(0, config.CpuEmbeddings);
        }

        [Fact]
        public void TheSeedReachesTheNativeConfig()
        {
            Assert.Equal(56, System.Runtime.InteropServices.Marshal.SizeOf<Native.KjarniGenerationConfig>());
            Assert.Equal(32, (int)System.Runtime.InteropServices.Marshal.OffsetOf<Native.KjarniGenerationConfig>("Seed"));
            Assert.Equal(-1, Chat.ToNativeConfig(GenerationConfig.Default()).Seed);
            var config = GenerationConfig.Default();
            config.Seed = 1234;
            Assert.Equal(1234, Chat.ToNativeConfig(config).Seed);
            config.Seed = -7;
            Assert.Equal(-1, Chat.ToNativeConfig(config).Seed);
        }

        [Fact]
        public void TheOutputFormatReachesTheNativeConfig()
        {
            Assert.Equal(40, (int)System.Runtime.InteropServices.Marshal.OffsetOf<Native.KjarniGenerationConfig>("OutputFormat"));
            Assert.Equal(48, (int)System.Runtime.InteropServices.Marshal.OffsetOf<Native.KjarniGenerationConfig>("OutputSpec"));
            foreach (var (output, format, spec) in new (OutputFormat?, int, string?)[]
            {
                (null, 0, null),
                (OutputFormat.Json, 1, null),
                (OutputFormat.JsonSchema("{\"title\": \"þ\"}"), 2, "{\"title\": \"þ\"}"),
                (OutputFormat.Lark("start: \"yes\""), 3, "start: \"yes\""),
            })
            {
                var config = GenerationConfig.Default();
                config.Output = output;
                var native = new NativeGeneration(config);
                Assert.Equal(format, native.Config.OutputFormat);
                Assert.Equal(spec, System.Runtime.InteropServices.Marshal.PtrToStringUTF8(native.Config.OutputSpec));
                native.Dispose();
                Assert.Equal(IntPtr.Zero, native.Config.OutputSpec);
            }
        }

        [SkippableFact]
        public void AChatSaysWhatItRunsAndFallsBackToTheCpu()
        {
            Heavy.SkipIfSet();
            // One byte of free VRAM: the chat runs on the CPU and says why.
            using var chat = new Chat("qwen2.5-0.5b-instruct-gguf", quiet: true, device: "gpu",
                                      fallback: true, freeMemory: 1);
            Assert.Equal("qwen2.5-0.5b-instruct-gguf", chat.WeightsName);
            Assert.Equal("Q4_K_M", chat.WeightsPrecision);
            Assert.True(chat.IsGguf);
            Assert.False(chat.OnGpu);
            Assert.EndsWith("running on the CPU, which is slower", chat.FallbackReason);
        }

        [SkippableFact]
        public void ARepliesFormatIsHeld()
        {
            Heavy.SkipIfSet();
            using var chat = new Chat("qwen2.5-0.5b-instruct", quiet: true, quantized: true);
            var config = GenerationConfig.Greedy();
            config.MaxNewTokens = 60;
            config.Output = OutputFormat.JsonSchema(
                "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"maxLength\": 20}, " +
                "\"country\": {\"enum\": [\"France\", \"Spain\"]}}, \"required\": [\"city\", \"country\"], " +
                "\"additionalProperties\": false}");
            const string ask = "Tell me about the capital of France in a sentence.";
            var streamed = new System.Text.StringBuilder();
            chat.Stream(ask, config, t => { streamed.Append(t); return true; });
            using var conversation = chat.Conversation();
            foreach (var reply in new[]
            {
                chat.Send(ask, config),
                streamed.ToString(),
                chat.SendWithHistory(Array.Empty<ChatTurn>(), ask, config),
                conversation.Send(ask, config),
            })
            {
                using var json = System.Text.Json.JsonDocument.Parse(reply);
                Assert.Equal("France", json.RootElement.GetProperty("country").GetString());
            }

            config.Output = OutputFormat.Lark("start: \"yes\" | \"no\"");
            Assert.Contains(chat.Send("Is Paris in France?", config), new[] { "yes", "no" });

            config.Output = OutputFormat.JsonSchema("{\"type\": \"nonsense\"}");
            var e = Assert.Throws<KjarniException>(() => chat.Send("Hi", config));
            Assert.Contains("nonsense", e.Message);
        }

        [SkippableFact]
        public void QuantizedChatReplies()
        {
            Heavy.SkipIfSet();
            using var chat = new Chat("qwen2.5-0.5b-instruct", quiet: true, quantized: true);
            var config = GenerationConfig.Greedy();
            config.MaxNewTokens = 16;
            var reply = chat.Send("What is the capital of France? Answer in one word.", config);
            Assert.Contains("paris", reply, StringComparison.OrdinalIgnoreCase);
        }

        [SkippableFact]
        public void TokensAreCountedAsTheTokenizerCountsThem()
        {
            Heavy.SkipIfSet();
            using var chat = new Chat("qwen2.5-0.5b-instruct", quiet: true, quantized: true);
            // transformers' tokenizer gives 5 ids for this text.
            Assert.Equal(5, chat.CountTokens("The capital of Iceland is"));
        }
    }
}
