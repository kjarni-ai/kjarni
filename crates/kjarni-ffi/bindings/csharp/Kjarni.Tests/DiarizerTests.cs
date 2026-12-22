using System;
using System.Collections.Generic;
using System.Linq;
using Xunit;

namespace Kjarni.Tests
{
    public class DiarizerTests
    {
        // transformers 5.25.1's extract_speaker_dict on two_speakers.flac:
        // Kennedy, a LibriVox reader, then Kennedy again.
        private static readonly (int Speaker, float Start, float End)[] TwoSpeakerTurns =
        {
            (0, 0.32f, 2.35f), (0, 3.28f, 4.77f), (0, 5.36f, 10.64f), (1, 11.75f, 13.40f),
            (1, 15.34f, 29.00f), (0, 29.81f, 31.84f), (0, 32.79f, 34.16f), (0, 34.88f, 35.00f),
        };

        [SkippableFact]
        public void TurnsMatchTransformers()
        {
            Heavy.SkipIfSet();
            using var diarizer = new Diarizer(quiet: true);
            var d = diarizer.Diarize(Fixtures.TwoSpeakers);
            Assert.Equal(2, d.Speakers);
            Assert.InRange(d.DurationSecs, 34.95f, 35.05f);
            Assert.Equal(TwoSpeakerTurns.Length, d.Turns.Count);
            foreach (var (turn, want) in d.Turns.Zip(TwoSpeakerTurns))
            {
                Assert.Equal(want.Speaker, turn.Speaker);
                Assert.InRange(turn.Start, want.Start - 0.015f, want.Start + 0.015f);
                Assert.InRange(turn.End, want.End - 0.015f, want.End + 0.015f);
            }
            var rttm = d.ToRttm("two_speakers").Split('\n', StringSplitOptions.RemoveEmptyEntries);
            Assert.Equal(d.Turns.Count, rttm.Length);
            Assert.Equal(
                new[] { "SPEAKER", "two_speakers", "1", "11.750", "1.650", "<NA>", "<NA>", "speaker_2", "<NA>", "<NA>" },
                rttm[3].Split(' '));
        }

        [SkippableFact]
        public void KeepsToTheMostSpeakersGiven()
        {
            Heavy.SkipIfSet();
            using var diarizer = new Diarizer(maxSpeakers: 1, quiet: true);
            var d = diarizer.Diarize(Fixtures.TwoSpeakers);
            Assert.Equal(1, d.Speakers);
            Assert.All(d.Turns, t => Assert.Equal(0, t.Speaker));
        }

        [SkippableFact]
        public void SilenceHasNoSpeakers()
        {
            Heavy.SkipIfSet();
            using var diarizer = new Diarizer(quiet: true);
            var d = diarizer.Diarize(new float[16000], 16000);
            Assert.Empty(d.Turns);
            Assert.Equal(0, d.Speakers);
            Assert.Equal("", d.ToRttm());
            Assert.Throws<KjarniException>(() => diarizer.Diarize("/no/such/file.wav"));
        }

        [SkippableFact]
        public void VoicesNameSpeakersAndAnExactCountSplitsThem()
        {
            Heavy.SkipIfSet();
            Diarization alone;
            using (var diarizer = new Diarizer(quiet: true))
                alone = diarizer.Diarize(Fixtures.SpeechWav);
            Assert.Single(alone.Voices);
            var known = new Dictionary<string, float[]> { ["Kennedy"] = alone.Voices[0].Embedding };
            using (var named = new Diarizer(quiet: true, knownVoices: known))
                Assert.Equal(new[] { "Kennedy", null }, named.Diarize(Fixtures.TwoSpeakers).Voices.Select(v => v.Name));
            using var three = new Diarizer(quiet: true, numSpeakers: 3);
            var d = three.Diarize(Fixtures.TwoSpeakers);
            Assert.Equal(3, d.Speakers);
            Assert.Equal(3, d.Voices.Count);
            var secs = new[] { 12.32f, 13.81f, 1.5f };
            for (int i = 0; i < 3; i++)
                Assert.InRange(d.Voices[i].SpeechSecs, secs[i] - 0.05f, secs[i] + 0.05f);
        }

        [SkippableFact]
        public void NativeStructsMatchTheCLayout()
        {
            Skip.IfNot(IntPtr.Size == 8, "sizes are for 64-bit builds");
            Assert.Equal(48, System.Runtime.InteropServices.Marshal.SizeOf<Native.KjarniDiarizerConfig>());
            Assert.Equal(48, System.Runtime.InteropServices.Marshal.SizeOf<Native.KjarniDiarization>());
        }

        [Fact]
        public void NoSpeakersIsRefused()
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new Diarizer(maxSpeakers: 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => new Diarizer(numSpeakers: 0));
        }
    }
}
