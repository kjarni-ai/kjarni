import array
import unittest
import wave

from _support import DRUMS_WAV
from kjarni import BeatTracker, KjarniException

# beat_this 1.1.0's own times for drums_120bpm.wav with the small model (the
# Rust tests pin the same values from the same reference run).
BEATS = [round(0.26 + 0.5 * i, 2) for i in range(24)]
DOWNBEATS = [0.26, 2.26, 4.26, 6.26, 8.26, 10.26]


def _wav_samples(path):
    with wave.open(str(path)) as w:
        frames = w.readframes(w.getnframes())
        rate = w.getframerate()
    return [s / 32768.0 for s in array.array("h", frames)], rate


class BeatTrackerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tracker = BeatTracker(small=True, quiet=True)

    def test_a_file_gives_beat_this_s_own_beats(self):
        song = self.tracker.track(DRUMS_WAV)
        self.assertEqual(song.beats, BEATS)
        self.assertEqual(song.downbeats, DOWNBEATS)
        self.assertEqual(song.duration, 12.0)
        self.assertAlmostEqual(song.tempo_bpm, 120.0)

    def test_samples_give_the_file_beats(self):
        samples, rate = _wav_samples(DRUMS_WAV)
        self.assertEqual(self.tracker.track_audio(samples, rate), self.tracker.track(DRUMS_WAV))
        quiet = self.tracker.track_audio([0.0] * 44100, 22050)
        self.assertEqual((quiet.beats, quiet.tempo_bpm), ([], None))
        frames = self.tracker.frames_audio([0.0] * 44100, 22050)
        self.assertEqual(len(frames.beat), 101)
        self.assertTrue(all(v < 0 for v in frames.beat))

    def test_bad_input(self):
        with self.assertRaises(KjarniException):
            self.tracker.track("/no/such/file.wav")
        with self.assertRaises(KjarniException):
            self.tracker.track_audio([0.0] * 10, 0)


if __name__ == "__main__":
    unittest.main()
