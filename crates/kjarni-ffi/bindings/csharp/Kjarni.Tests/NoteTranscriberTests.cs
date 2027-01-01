using System;
using System.IO;
using System.Linq;
using Xunit;

namespace Kjarni.Tests
{
    public class NoteTranscriberTests
    {
        // basic-pitch 0.4.0's own notes for piano_synth.wav (the Rust tests pin the
        // same values from the same reference run).
        private const int PianoNotes = 13;
        private const double C4Start = 0.104490;
        private const double C4End = 0.998458;
        private const float C4Amplitude = 0.742878f;

        [Fact]
        public void AFileGivesTheOfficialNotes()
        {
            using var notes = new NoteTranscriber(quiet: true);
            var song = notes.Transcribe(Fixtures.PianoWav);
            Assert.Equal(2.5, song.DurationSecs, 6);
            Assert.Equal(PianoNotes, song.Notes.Count);
            var c4 = song.Notes[1];
            Assert.Equal((60, "C4"), (c4.Pitch, c4.Name));
            Assert.Equal(C4Start, c4.Start, 4);
            Assert.Equal(C4End, c4.End, 4);
            Assert.Equal(C4Amplitude, c4.Amplitude, 3);
            Assert.Equal(77, c4.Bends.Count);
        }

        [Fact]
        public void SamplesGiveTheFileNotesAndMidi()
        {
            using var notes = new NoteTranscriber(quiet: true);
            var (samples, rate) = TranscriberTests.ReadWav(Fixtures.PianoWav);
            var fromFile = notes.Transcribe(Fixtures.PianoWav);
            var fromSamples = notes.Transcribe(samples, rate);
            Assert.Equal(fromFile.Notes.Select(n => (n.Start, n.End, n.Pitch, n.Amplitude)),
                fromSamples.Notes.Select(n => (n.Start, n.End, n.Pitch, n.Amplitude)));
            Assert.Empty(notes.Transcribe(new float[22050], 22050).Notes);

            var path = Path.Combine(Path.GetTempPath(), $"kjarni-notes-{Guid.NewGuid():N}.mid");
            try
            {
                fromFile.WriteMidi(path);
                var midi = File.ReadAllBytes(path);
                Assert.Equal("MThd", System.Text.Encoding.ASCII.GetString(midi, 0, 4));
                Assert.True(midi.Length > 100);
            }
            finally
            {
                File.Delete(path);
            }
        }

        [Fact]
        public void FramesAndAStream()
        {
            using var notes = new NoteTranscriber(quiet: true);
            var frames = notes.Frames(Fixtures.PianoWav);
            Assert.Equal(215, frames.Frames);
            Assert.Equal(215 * 264, frames.Contour.Length);
            var held = Enumerable.Range(21, 88).Where(p => frames.Sounding(43, p) > 0.5f).ToArray();
            Assert.Equal(new[] { 60, 64, 67 }, held);

            using var stream = notes.Stream(22050);
            var audio = Enumerable.Range(0, 22050).Select(i => MathF.Sin(i * 0.0627f) * 0.3f).ToArray();
            long next = 0;
            for (int at = 0; at < audio.Length; at += 2000)
            {
                var f = stream.Push(audio.Skip(at).Take(2000).ToArray());
                if (f.Frames > 0)
                {
                    Assert.Equal(next, f.FirstFrame);
                    next += f.Frames;
                }
            }
            Assert.True(next > 60);
        }

        [Fact]
        public void BadInputIsAnError()
        {
            Assert.ThrowsAny<KjarniException>(() => new NoteTranscriber(onsetThreshold: 2f, quiet: true));
            Assert.Throws<ArgumentOutOfRangeException>(() => new NoteTranscriber(minFrequency: -5, quiet: true));
            using var notes = new NoteTranscriber(quiet: true);
            Assert.ThrowsAny<KjarniException>(() => notes.Transcribe("/no/such/file.wav"));
        }
    }
}
