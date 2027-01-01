using System;
using System.Linq;
using Xunit;

namespace Kjarni.Tests
{
    public class BeatTrackerTests
    {
        // beat_this 1.1.0's own times for drums_120bpm.wav with the small model (the
        // Rust tests pin the same values from the same reference run).
        private static readonly double[] Beats = Enumerable.Range(0, 24).Select(i => (26 + 50 * i) / 100.0).ToArray();
        private static readonly double[] Downbeats = { 0.26, 2.26, 4.26, 6.26, 8.26, 10.26 };

        [Fact]
        public void AFileGivesBeatThisOwnBeats()
        {
            using var tracker = new BeatTracker(small: true, quiet: true);
            var song = tracker.Track(Fixtures.DrumsWav);
            Assert.Equal(Beats, song.Beats);
            Assert.Equal(Downbeats, song.Downbeats);
            Assert.Equal(12.0, song.DurationSecs);
            Assert.Equal(120.0, song.TempoBpm!.Value, 6);
        }

        [Fact]
        public void SamplesGiveTheFileBeats()
        {
            using var tracker = new BeatTracker(small: true, quiet: true);
            var (samples, rate) = TranscriberTests.ReadWav(Fixtures.DrumsWav);
            var song = tracker.Track(samples, rate);
            Assert.Equal(Beats, song.Beats);
            var quiet = tracker.Track(new float[44100], 22050);
            Assert.Empty(quiet.Beats);
            Assert.Null(quiet.TempoBpm);
            var frames = tracker.Frames(new float[44100], 22050);
            Assert.Equal(101, frames.Beat.Length);
            Assert.All(frames.Beat, v => Assert.True(v < 0));
        }

        [Fact]
        public void BadInputIsAnError()
        {
            using var tracker = new BeatTracker(small: true, quiet: true);
            Assert.ThrowsAny<KjarniException>(() => tracker.Track("/no/such/file.wav"));
            Assert.Throws<ArgumentOutOfRangeException>(() => tracker.Track(new float[10], 0));
        }
    }
}
