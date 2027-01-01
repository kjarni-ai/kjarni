using System;
using System.IO;
using System.Linq;
using Xunit;

namespace Kjarni.Tests
{
    public class StemSeparatorTests
    {
        private static double Power(float[] c) => c.Select(v => (double)v * v).Sum() / c.Length;

        [SkippableFact]
        public void AFileSplitsIntoFourStemsOfItsLength()
        {
            Heavy.SkipIfSet();
            using var separator = new StemSeparator(quiet: true);
            var calls = 0;
            Assert.ThrowsAny<Exception>(() => separator.Separate(Fixtures.DrumsWav, (_, _) =>
            {
                calls++;
                return false;
            }));
            Assert.Equal(1, calls);

            var song = separator.Separate(Fixtures.DrumsWav);
            Assert.Equal(new[] { "vocals", "drums", "bass", "other" }, song.All.Select(s => s.Name));
            Assert.Equal(22050, song.SampleRate);
            Assert.Equal(12.0, song.DurationSecs);
            Assert.All(song.All, s => Assert.Equal(12 * 22050, s.Right.Length));
            Assert.True(Power(song["drums"].Left) > 1e4 * Power(song["vocals"].Left));

            using var dir = new TempDir("kjarni-stems-test");
            var paths = song.WriteWavs(dir.Path);
            Assert.Equal(new[] { "vocals.wav", "drums.wav", "bass.wav", "other.wav" },
                paths.Select(Path.GetFileName));
            Assert.Equal((byte)'R', File.ReadAllBytes(paths[1])[0]);
        }

        [Fact]
        public void StemsNeedChannelsOfOneLength()
        {
            Assert.Throws<ArgumentException>(() => new Stem("vocals", new float[4], new float[3]));
        }
    }
}
