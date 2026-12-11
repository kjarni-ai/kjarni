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
            Assert.Equal(40, System.Runtime.InteropServices.Marshal.SizeOf<Native.KjarniGenerationConfig>());
            Assert.Equal(32, (int)System.Runtime.InteropServices.Marshal.OffsetOf<Native.KjarniGenerationConfig>("Seed"));
            Assert.Equal(-1, Chat.ToNativeConfig(GenerationConfig.Default()).Seed);
            var config = GenerationConfig.Default();
            config.Seed = 1234;
            Assert.Equal(1234, Chat.ToNativeConfig(config).Seed);
            config.Seed = -7;
            Assert.Equal(-1, Chat.ToNativeConfig(config).Seed);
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
