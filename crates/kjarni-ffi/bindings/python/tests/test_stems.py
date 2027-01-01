import os
import tempfile
import unittest

from _support import DRUMS_WAV, heavy
from kjarni import KjarniException, StemSeparator


@heavy
class StemSeparatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.separator = StemSeparator(quiet=True)

    def test_a_file_splits_into_four_stems_of_its_length(self):
        song = self.separator.separate(DRUMS_WAV)
        self.assertEqual([s.name for s in song.stems], ["vocals", "drums", "bass", "other"])
        self.assertEqual(song.sample_rate, 22050)
        self.assertEqual(song.duration, 12.0)
        for s in song.stems:
            self.assertEqual((len(s.left), len(s.right)), (12 * 22050, 12 * 22050))
        loud = lambda c: sum(v * v for v in c) / len(c)
        self.assertGreater(loud(song["drums"].left), 1e4 * loud(song["vocals"].left))
        with tempfile.TemporaryDirectory() as d:
            paths = song.write_wavs(d)
            self.assertEqual([os.path.basename(p) for p in paths],
                             ["vocals.wav", "drums.wav", "bass.wav", "other.wav"])
            with open(paths[1], "rb") as f:
                self.assertEqual(f.read(4), b"RIFF")

    def test_returning_false_cancels(self):
        calls = []
        with self.assertRaises(KjarniException):
            self.separator.separate_audio([0.0] * 4 * 22050, 22050,
                                          progress=lambda done, total: calls.append(done) or False)
        self.assertEqual(calls, [1])

    def test_a_bad_quality_is_refused(self):
        with self.assertRaises(ValueError):
            StemSeparator(quality="best")


if __name__ == "__main__":
    unittest.main()
