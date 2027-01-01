import array
import math
import os
import tempfile
import unittest
import wave

from _support import PIANO_WAV
from kjarni import KjarniException, NoteTranscriber

# basic-pitch 0.4.0's own notes for piano_synth.wav (the Rust tests pin the
# same values from the same reference run): (start, end, pitch, amplitude).
PIANO_NOTES = 13
PIANO_C4 = (0.104490, 0.998458, 60, 0.742878)


def _wav_samples(path):
    with wave.open(str(path)) as w:
        frames = w.readframes(w.getnframes())
        rate = w.getframerate()
    pcm = array.array("h", frames)
    return [s / 32768.0 for s in pcm], rate


class NoteTranscriberTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notes = NoteTranscriber(quiet=True)

    def test_a_file_gives_the_official_notes(self):
        song = self.notes.transcribe(PIANO_WAV)
        self.assertAlmostEqual(song.duration, 2.5, places=6)
        self.assertEqual(len(song.notes), PIANO_NOTES)
        c4 = song.notes[1]
        self.assertEqual((c4.pitch, c4.name), (PIANO_C4[2], "C4"))
        self.assertAlmostEqual(c4.start, PIANO_C4[0], places=4)
        self.assertAlmostEqual(c4.end, PIANO_C4[1], places=4)
        self.assertAlmostEqual(c4.amplitude, PIANO_C4[3], places=3)
        self.assertEqual(len(c4.bends), 77)
        self.assertEqual([n.start for n in song.notes], sorted(n.start for n in song.notes))

    def test_samples_give_the_file_notes_and_midi(self):
        samples, rate = _wav_samples(PIANO_WAV)
        song = self.notes.transcribe(PIANO_WAV)
        self.assertEqual(self.notes.transcribe_audio(samples, rate), song)
        self.assertEqual(self.notes.transcribe_audio([0.0] * 22050, 22050).notes, [])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "piano.mid")
            song.write_midi(path)
            with open(path, "rb") as f:
                midi = f.read()
        self.assertEqual(midi[:4], b"MThd")
        self.assertEqual(midi.count(b"MTrk"), 2)

    def test_frames_and_a_stream(self):
        frames = self.notes.frames(PIANO_WAV)
        self.assertEqual(len(frames.note), 215)
        self.assertEqual((len(frames.note[0]), len(frames.contour[0])), (88, 264))
        held = [p for p in range(21, 109) if frames.sounding(43, p) > 0.5]
        self.assertEqual(held, [60, 64, 67])

        stream = self.notes.stream(22050)
        audio = [math.sin(i * 0.0627) * 0.3 for i in range(22050)]
        next_frame = 0
        for i in range(0, len(audio), 2000):
            f = stream.push(audio[i:i + 2000])
            if f.note:
                self.assertEqual(f.first_frame, next_frame)
                next_frame += len(f.note)
        self.assertGreater(next_frame, 60)

    def test_bad_input(self):
        with self.assertRaises(KjarniException):
            NoteTranscriber(onset_threshold=2.0, quiet=True)
        with self.assertRaises(ValueError):
            NoteTranscriber(min_frequency=-5, quiet=True)
        with self.assertRaises(KjarniException):
            self.notes.transcribe("/no/such/file.wav")
        with self.assertRaises(KjarniException):
            self.notes.stream(0)


if __name__ == "__main__":
    unittest.main()
