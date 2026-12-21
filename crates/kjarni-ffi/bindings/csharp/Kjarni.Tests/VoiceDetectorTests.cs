using System;
using System.Linq;
using Xunit;

namespace Kjarni.Tests
{
    public class VoiceDetectorTests
    {
        // Silero VAD's own segments for two_speakers.flac, from the official
        // get_speech_timestamps (silero-vad 6.3) with its defaults, in samples at
        // 16 kHz (the Rust tests pin the same values).
        private const int TwoSpeakerSegments = 13;
        private const float FirstStart = 4640 / 16000f;
        private const float FirstEnd = 35296 / 16000f;

        [SkippableFact]
        public void AFileGivesTheOfficialSegments()
        {
            Heavy.SkipIfSet();
            using var vad = new VoiceDetector(quiet: true);
            var d = vad.Detect(Fixtures.TwoSpeakers);
            Assert.InRange(d.DurationSecs, 34.95f, 35.05f);
            Assert.Equal(TwoSpeakerSegments, d.Segments.Count);
            Assert.Equal(FirstStart, d.Segments[0].Start, 4);
            Assert.Equal(FirstEnd, d.Segments[0].End, 4);
            Assert.InRange(d.SpeechSecs, 1f, d.DurationSecs);
        }

        [SkippableFact]
        public void SamplesAndAStreamAgreeWithTheFile()
        {
            Heavy.SkipIfSet();
            using var vad = new VoiceDetector(quiet: true);
            var (samples, rate) = TranscriberTests.ReadWav(Fixtures.SpeechWav);
            var fromFile = vad.Detect(Fixtures.SpeechWav);
            var fromSamples = vad.Detect(samples, rate);
            Assert.Equal(fromFile.Segments, fromSamples.Segments);
            Assert.Empty(vad.Detect(new float[32000], 16000).Segments);

            using var stream = vad.Stream(rate);
            var probs = new System.Collections.Generic.List<float>();
            for (int at = 0; at < samples.Length; at += 1000)
                probs.AddRange(stream.Push(samples.Skip(at).Take(1000).ToArray()));
            probs.AddRange(stream.Finish());
            Assert.Equal((samples.Length + 511) / 512, probs.Count);
            Assert.Contains(probs, p => stream.IsSpeech(p));
            Assert.All(probs, p => Assert.InRange(p, 0f, 1f));
        }

        [SkippableFact]
        public void BadInputIsRefused()
        {
            Heavy.SkipIfSet();
            Assert.Throws<ArgumentOutOfRangeException>(() => new VoiceDetector(maxSpeechSecs: 0));
            Assert.Throws<KjarniException>(() => new VoiceDetector(threshold: 2f, quiet: true));
            using var vad = new VoiceDetector(quiet: true);
            Assert.Throws<KjarniException>(() => vad.Detect("/no/such/file.wav"));
            Assert.Throws<ArgumentOutOfRangeException>(() => vad.Detect(new float[4], 0));
        }
    }
}
