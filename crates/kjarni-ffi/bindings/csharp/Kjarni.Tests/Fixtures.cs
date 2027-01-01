using System;
using System.IO;

namespace Kjarni.Tests
{
    /// <summary>
    /// Paths to the repo's shared test fixtures, found by walking up from the test
    /// binary so the tests run from any working directory.
    /// </summary>
    internal static class Fixtures
    {
        public static string RepoRoot { get; } = FindRoot();

        public static string SpeechWav => Path.Combine(RepoRoot, "crates", "kjarni", "tests", "fixtures", "speech.wav");

        /// <summary>Kennedy, a LibriVox reader, then Kennedy again; 35 seconds.</summary>
        public static string TwoSpeakers => Path.Combine(RepoRoot, "crates", "kjarni", "tests", "fixtures", "two_speakers.flac");

        /// <summary>A LibriVox reading of the Gettysburg Address, its first 40 seconds.</summary>
        public static string Gettysburg => Path.Combine(RepoRoot, "crates", "kjarni", "tests", "fixtures", "gettysburg_40s.mp3");

        /// <summary>A synthesized piano: a C major chord, then a run; 2.5 seconds at 22,050 Hz.</summary>
        public static string PianoWav => Path.Combine(RepoRoot, "crates", "kjarni", "tests", "fixtures", "piano_synth.wav");
        /// <summary>A drum-and-chords loop at 120 bpm in 4/4; 12 seconds at 22,050 Hz.</summary>
        public static string DrumsWav => Path.Combine(RepoRoot, "crates", "kjarni", "tests", "fixtures", "drums_120bpm.wav");

        public static string Photos => Path.Combine(RepoRoot, "tests", "fixtures", "clip", "photos");

        private static string FindRoot()
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir != null && !File.Exists(Path.Combine(dir.FullName, "crates", "kjarni-ffi", "Cargo.toml")))
                dir = dir.Parent;
            return dir?.FullName ?? throw new InvalidOperationException("repo root not found above " + AppContext.BaseDirectory);
        }
    }

    /// <summary>
    /// Tests needing a model of several hundred megabytes skip on CI (GitHub
    /// Actions sets CI), so CI runs the rest without the downloads; the nightly
    /// test-everything.sh runs them. Call first, before anything loads a model.
    /// </summary>
    internal static class Heavy
    {
        public static void SkipIfSet() =>
            Xunit.Skip.If(!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("CI")),
                "heavy test, skipped on CI");
    }

    /// <summary>
    /// A scratch directory, emptied first and removed on dispose.
    /// </summary>
    internal sealed class TempDir : IDisposable
    {
        public string Path { get; }

        public TempDir(string name)
        {
            Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), name);
            if (Directory.Exists(Path)) Directory.Delete(Path, true);
            Directory.CreateDirectory(Path);
        }

        public void Dispose()
        {
            try { Directory.Delete(Path, true); } catch (IOException) { }
        }
    }
}
