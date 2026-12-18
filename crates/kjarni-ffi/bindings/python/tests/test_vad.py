import array
import unittest
import wave

from _support import SPEECH_WAV, TWO_SPEAKERS, heavy
from kjarni import KjarniException, VoiceDetector

# Silero VAD's own segments for two_speakers.flac, from the official
# get_speech_timestamps (silero-vad 6.3) with its defaults, in samples at
# 16 kHz (the Rust tests pin the same values).
TWO_SPEAKER_FIRST = (4640, 35296)
TWO_SPEAKER_SEGMENTS = 13


def _wav_samples(path):
    with wave.open(str(path)) as w:
        frames = w.readframes(w.getnframes())
        rate = w.getframerate()
    pcm = array.array("h", frames)
    return [s / 32768.0 for s in pcm], rate


@heavy
class VoiceDetectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vad = VoiceDetector(quiet=True)

    def test_a_file_gives_the_official_segments(self):
        d = self.vad.detect(TWO_SPEAKERS)
        self.assertAlmostEqual(d.duration, 35.0, delta=0.05)
        self.assertEqual(len(d.segments), TWO_SPEAKER_SEGMENTS)
        self.assertAlmostEqual(d.segments[0].start, TWO_SPEAKER_FIRST[0] / 16000, places=4)
        self.assertAlmostEqual(d.segments[0].end, TWO_SPEAKER_FIRST[1] / 16000, places=4)
        self.assertTrue(0 < d.speech_secs < d.duration)

    def test_samples_and_a_stream(self):
        samples, rate = _wav_samples(SPEECH_WAV)
        self.assertEqual(self.vad.detect_audio(samples, rate), self.vad.detect(SPEECH_WAV))
        self.assertEqual(self.vad.detect_audio([0.0] * 32000, 16000).segments, [])
        stream = self.vad.stream(rate)
        probs = []
        for i in range(0, len(samples), 1000):
            probs += stream.push(samples[i:i + 1000])
        probs += stream.finish()
        self.assertEqual(len(probs), -(-len(samples) // 512))
        self.assertTrue(any(stream.is_speech(p) for p in probs))
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            VoiceDetector(max_speech_secs=0)
        with self.assertRaises(KjarniException):
            VoiceDetector(threshold=2.0, quiet=True)
        with self.assertRaises(KjarniException):
            self.vad.detect("/no/such/file.wav")


if __name__ == "__main__":
    unittest.main()
