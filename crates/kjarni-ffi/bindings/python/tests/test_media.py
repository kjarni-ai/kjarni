import array
import unittest
import wave

from _support import GETTYSBURG, PHOTOS, SPEECH_WAV, TWO_SPEAKERS, TempDir, heavy
from kjarni import (
    CancelToken,
    Diarizer,
    ImageIndex,
    TranscriptionStage,
    KjarniException,
    LiveWord,
    SAME_SPEAKER_THRESHOLD,
    Segment,
    Transcriber,
    Transcript,
    Translator,
    segments_to_srt,
    segments_to_vtt,
    voice_similarity,
)


class SubtitleFormattingTest(unittest.TestCase):
    def test_empty_segments(self):
        self.assertEqual(segments_to_srt([]), "")
        self.assertEqual(segments_to_vtt([]), "WEBVTT\n\n")

    def test_short_and_empty_segments(self):
        segs = [
            Segment(0.0, 1.5, "  Hello there. "),
            Segment(1.5, 2.0, "  \n\t  "),
            Segment(61.25, 3725.004, " General\n\tKenobi. "),
        ]
        self.assertEqual(
            segments_to_srt(segs),
            "1\n00:00:00,000 --> 00:00:01,500\nHello there.\n\n"
            "2\n00:01:01,250 --> 01:02:05,004\nGeneral Kenobi.\n\n",
        )
        self.assertEqual(
            segments_to_vtt(segs),
            "WEBVTT\n\n"
            "00:00:00.000 --> 00:00:01.500\nHello there.\n\n"
            "00:01:01.250 --> 01:02:05.004\nGeneral Kenobi.\n\n",
        )

    def test_wraps_over_42_chars_into_two_lines(self):
        segs = [
            Segment(
                0.0,
                4.0,
                "This is a moderately long subtitle line that should wrap onto two lines.",
            )
        ]
        self.assertEqual(
            segments_to_srt(segs),
            "1\n00:00:00,000 --> 00:00:04,000\n"
            "This is a moderately long subtitle line\n"
            "that should wrap onto two lines.\n\n",
        )

    def test_splits_very_long_segment_proportionally(self):
        segs = [
            Segment(
                10.0,
                20.0,
                "Alpha bravo charlie delta echo foxtrot golf "
                "hotel india juliet kilo lima mike november "
                "oscar papa quebec.",
            )
        ]
        self.assertEqual(
            segments_to_srt(segs),
            "1\n00:00:10,000 --> 00:00:17,404\n"
            "Alpha bravo charlie delta echo foxtrot\n"
            "golf hotel india juliet kilo lima mike\n\n"
            "2\n00:00:17,404 --> 00:00:20,000\n"
            "november oscar papa quebec.\n\n",
        )

    def test_single_word_over_42_chars_stays_intact(self):
        long_word = "supercalifragilisticexpialidociousandmorewords"
        segs = [Segment(0.0, 6.0, f"Prefix {long_word} suffix")]
        self.assertEqual(
            segments_to_srt(segs),
            f"1\n00:00:00,000 --> 00:00:05,390\nPrefix\n{long_word}\n\n"
            "2\n00:00:05,390 --> 00:00:06,000\nsuffix\n\n",
        )

    def test_unicode_character_count(self):
        line = "Þórður sagði halló við alla í Reykjavík í"
        self.assertEqual(len(line), 41)
        segs = [Segment(0.0, 3.0, f"{line} dag.")]
        self.assertEqual(
            segments_to_srt(segs),
            f"1\n00:00:00,000 --> 00:00:03,000\n{line}\ndag.\n\n",
        )

    def test_timestamp_rounding_and_bounds(self):
        segs = [
            Segment(0.0, 0.9996, "Rounding up."),
            Segment(float("nan"), float("inf"), "Non-finite."),
            Segment(-2.5, -1.0, "Negative."),
            Segment(5.0, 3.0, "Reversed."),
        ]
        self.assertEqual(
            segments_to_srt(segs),
            "1\n00:00:00,000 --> 00:00:01,000\nRounding up.\n\n"
            "2\n00:00:00,000 --> 00:00:00,000\nNon-finite.\n\n"
            "3\n00:00:00,000 --> 00:00:00,000\nNegative.\n\n"
            "4\n00:00:05,000 --> 00:00:05,000\nReversed.\n\n",
        )

    def test_vtt_escapes_arrow(self):
        segs = [Segment(0.0, 2.0, "From A --> B and x-->y")]
        self.assertEqual(
            segments_to_vtt(segs),
            "WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nFrom A -- > B and x-- >y\n\n",
        )

    def test_transcript_methods_and_fallback(self):
        transcript = Transcript("  Just full text. ", "en", 4.5, [])
        self.assertEqual(
            transcript.to_srt(),
            "1\n00:00:00,000 --> 00:00:04,500\nJust full text.\n\n",
        )
        self.assertEqual(
            transcript.to_vtt(),
            "WEBVTT\n\n00:00:00.000 --> 00:00:04.500\nJust full text.\n\n",
        )
        empty = Transcript("   ", "en", 1.0, [])
        self.assertEqual(empty.to_srt(), "")
        self.assertEqual(empty.to_vtt(), "WEBVTT\n\n")
        for bad in (float("nan"), float("inf"), -2.0):
            self.assertEqual(
                Transcript("Hi.", "en", bad, []).to_srt(),
                "1\n00:00:00,000 --> 00:00:00,000\nHi.\n\n",
            )
        timed = Transcript("ignored", "en", 9.0, [Segment(0.0, 1.0, "One.")])
        self.assertEqual(timed.to_srt(), "1\n00:00:00,000 --> 00:00:01,000\nOne.\n\n")

    def test_native_struct_sizes(self):
        import ctypes
        from kjarni import transcriber as t
        if ctypes.sizeof(ctypes.c_void_p) != 8:
            self.skipTest("sizes are for 64-bit builds")
        self.assertEqual(ctypes.sizeof(t.KjarniTranscriptionSegment), 24)
        self.assertEqual(ctypes.sizeof(t.KjarniTranscriptionWord), 32)
        self.assertEqual(ctypes.sizeof(t.KjarniTranscription), 72)
        self.assertEqual(ctypes.sizeof(t.KjarniTranscriberConfig), 88)
        self.assertEqual(ctypes.sizeof(t.KjarniSpeakerVoice), 784)
        from kjarni import diarizer as d
        self.assertEqual(ctypes.sizeof(d.KjarniDiarizerConfig), 48)
        self.assertEqual(ctypes.sizeof(d.KjarniDiarization), 48)
        self.assertEqual(t.KjarniTranscriberConfig.num_speakers.offset, 60)

    def test_cues_name_their_speaker(self):
        segs = [Segment(0.0, 1.5, " Ask not.", speaker=1), Segment(1.5, 2.0, " Hm.")]
        self.assertEqual(
            segments_to_srt(segs),
            "1\n00:00:00,000 --> 00:00:01,500\nSpeaker 2: Ask not.\n\n"
            "2\n00:00:01,500 --> 00:00:02,000\nHm.\n\n",
        )
        self.assertEqual(
            Transcript("", "en", 2.0, segs).to_vtt(),
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\n<v Speaker 2>Ask not.\n\n"
            "00:00:01.500 --> 00:00:02.000\nHm.\n\n",
        )

    def test_known_voices_name_their_speakers(self):
        from kjarni import SpeakerVoice
        segs = [Segment(0.0, 1.0, " Ask not.", speaker=0), Segment(1.0, 2.0, " Four score.", speaker=1)]
        voices = [SpeakerVoice(0, [0.0] * 192, 1.0, "Host"), SpeakerVoice(1, [0.0] * 192, 1.0)]
        t = Transcript("", "en", 2.0, segs, voices)
        self.assertEqual(
            t.to_srt(),
            "1\n00:00:00,000 --> 00:00:01,000\nHost: Ask not.\n\n"
            "2\n00:00:01,000 --> 00:00:02,000\nSpeaker 2: Four score.\n\n",
        )
        self.assertEqual(
            t.to_vtt(),
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v Host>Ask not.\n\n"
            "00:00:01.000 --> 00:00:02.000\n<v Speaker 2>Four score.\n\n",
        )


@heavy
class SpeakerTest(unittest.TestCase):
    def test_says_who_speaks_each_word(self):
        transcriber = Transcriber(language="en", quiet=True, speakers=True)
        t = transcriber.transcribe_file(TWO_SPEAKERS)
        turns = []
        for s in t.segments:
            self.assertIsNotNone(s.speaker)
            self.assertTrue(s.words)
            self.assertTrue(all(w.speaker == s.speaker for w in s.words))
            if not turns or turns[-1] != s.speaker:
                turns.append(s.speaker)
        # Kennedy, the reader, then Kennedy again.
        self.assertEqual(turns, [0, 1, 0])

    def test_keeps_to_the_most_speakers_given(self):
        transcriber = Transcriber(language="en", quiet=True, speakers=True, max_speakers=1)
        t = transcriber.transcribe_file(TWO_SPEAKERS)
        words = [w for s in t.segments for w in s.words]
        self.assertTrue(words)
        self.assertTrue(all(w.speaker == 0 for w in words))
        # Whisper's words say how sure it was of each.
        self.assertTrue(all(0.0 <= w.probability <= 1.0 for w in words))

    def test_recognises_a_voice_in_another_recording(self):
        # Kennedy alone in speech.wav, then in two_speakers.flac: his voice
        # matches speaker 0 there (0.9896 in the Rust tests), not the reader.
        transcriber = Transcriber(language="en", quiet=True, speakers=True)
        kennedy = transcriber.transcribe_file(SPEECH_WAV).voices[0].embedding
        two = transcriber.transcribe_file(TWO_SPEAKERS)
        self.assertEqual([v.speaker for v in two.voices], [0, 1])
        self.assertAlmostEqual(voice_similarity(kennedy, two.voices[0].embedding), 0.9896, places=3)
        self.assertLess(voice_similarity(kennedy, two.voices[1].embedding), SAME_SPEAKER_THRESHOLD)

        named = Transcriber(language="en", quiet=True, speakers=True, known_voices={"Kennedy": kennedy})
        self.assertEqual([v.name for v in named.transcribe_file(TWO_SPEAKERS).voices], ["Kennedy", None])
        with self.assertRaisesRegex(ValueError, "192"):
            Transcriber(language="en", quiet=True, speakers=True, known_voices={"A": [1.0]})

    def test_a_prompt_reaches_the_model(self):
        transcriber = Transcriber(language="en", quiet=True, prompt="Read by Jon for LibreVox.")
        t = transcriber.transcribe_file(GETTYSBURG)
        self.assertIn("This is a LibreVox recording.", t.text)

    def test_reports_progress_and_stops_when_cancelled(self):
        transcriber = Transcriber(language="en", quiet=True, speakers=True)
        stages = []
        t = transcriber.transcribe_file(TWO_SPEAKERS, on_progress=lambda p: stages.append(p.stage))
        self.assertTrue(t.segments)
        self.assertEqual(set(stages), set(TranscriptionStage))

        token = CancelToken()
        seen = []

        def stop_at_decoding(p):
            seen.append(p.stage)
            if p.stage == TranscriptionStage.DECODING:
                token.cancel()

        with self.assertRaises(KjarniException):
            transcriber.transcribe_file(TWO_SPEAKERS, on_progress=stop_at_decoding, cancel=token)
        self.assertNotIn(TranscriptionStage.FINDING_SPEAKERS, seen)

        def fail(_):
            raise RuntimeError("from the handler")

        with self.assertRaisesRegex(RuntimeError, "from the handler"):
            transcriber.transcribe_file(TWO_SPEAKERS, on_progress=fail)
        self.assertEqual(transcriber.transcribe_file(TWO_SPEAKERS).text, t.text)
        words = [w for s in t.segments for w in s.words]
        self.assertIn((" country.", 0), [(w.text, w.speaker) for w in words])


# transformers 5.25.1's `extract_speaker_dict` on two_speakers.flac, as
# (speaker, start, end): Kennedy, a LibriVox reader, then Kennedy again.
TWO_SPEAKER_TURNS = [
    (0, 0.32, 2.35), (0, 3.28, 4.77), (0, 5.36, 10.64), (1, 11.75, 13.40),
    (1, 15.34, 29.00), (0, 29.81, 31.84), (0, 32.79, 34.16), (0, 34.88, 35.00),
]


@heavy
class DiarizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.diarizer = Diarizer(quiet=True)

    def test_turns_match_transformers(self):
        d = self.diarizer.diarize(TWO_SPEAKERS)
        self.assertEqual(d.speakers, 2)
        self.assertAlmostEqual(d.duration, 35.0, delta=0.05)
        self.assertEqual(len(d.turns), len(TWO_SPEAKER_TURNS))
        for turn, (speaker, start, end) in zip(d.turns, TWO_SPEAKER_TURNS):
            self.assertEqual(turn.speaker, speaker)
            self.assertAlmostEqual(turn.start, start, delta=0.015)
            self.assertAlmostEqual(turn.end, end, delta=0.015)
        rttm = d.to_rttm("two_speakers").splitlines()
        self.assertEqual(len(rttm), len(d.turns))
        self.assertEqual(rttm[3].split()[:5], ["SPEAKER", "two_speakers", "1", "11.750", "1.650"])
        self.assertEqual(rttm[3].split()[7], "speaker_2")

    def test_samples_and_a_limit(self):
        samples, rate = _wav_samples(SPEECH_WAV)
        self.assertEqual(self.diarizer.diarize_audio(samples, rate),
                         self.diarizer.diarize_audio(array.array("f", samples), rate))
        one = Diarizer(max_speakers=1, quiet=True).diarize(TWO_SPEAKERS)
        self.assertEqual(one.speakers, 1)
        self.assertTrue(all(t.speaker == 0 for t in one.turns))

    def test_voices_name_speakers_and_an_exact_count_splits_them(self):
        alone = self.diarizer.diarize(SPEECH_WAV)
        self.assertEqual(len(alone.voices), 1)
        named = Diarizer(
            quiet=True, known_voices={"Kennedy": alone.voices[0].embedding}
        ).diarize(TWO_SPEAKERS)
        self.assertEqual([v.name for v in named.voices], ["Kennedy", None])
        three = Diarizer(num_speakers=3, quiet=True).diarize(TWO_SPEAKERS)
        self.assertEqual(three.speakers, 3)
        for voice, secs in zip(three.voices, [12.32, 13.81, 1.5]):
            self.assertAlmostEqual(voice.speech_secs, secs, delta=0.05)
        self.assertEqual(len(three.voices), 3)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            Diarizer(max_speakers=0)
        with self.assertRaises(ValueError):
            Diarizer(num_speakers=0)
        with self.assertRaises(KjarniException):
            Diarizer(num_speakers=2, max_speakers=2, quiet=True)
        with self.assertRaises(KjarniException):
            self.diarizer.diarize("/no/such/file.wav")


@heavy
class TranscriberTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.transcriber = Transcriber(language="en", quiet=True)

    def test_transcribes_a_wav_file(self):
        t = self.transcriber.transcribe_file(SPEECH_WAV)
        self.assertTrue(t.text.strip())
        self.assertEqual(t.language, "en")
        self.assertGreater(t.duration_secs, 0)
        self.assertTrue(t.segments)
        for s in t.segments:
            self.assertGreaterEqual(s.end, s.start)

    def test_pcm_from_a_list_and_a_buffer(self):
        # A second of silence at 8 kHz exercises resampling; both input kinds must
        # reach the engine as the same samples.
        from_list = self.transcriber.transcribe([0.0] * 8000, 8000)
        from_buffer = self.transcriber.transcribe(array.array("f", [0.0] * 8000), 8000)
        self.assertEqual(from_list.text, from_buffer.text)

    def test_live_words_come_tentative_then_final(self):
        samples, rate = _wav_samples(SPEECH_WAV)
        block = rate // 50
        finals, tentative_pushes = [], 0
        with self.transcriber.live(rate) as live:
            for i in range(0, len(samples), block):
                got = live.push(array.array("f", samples[i:i + block]))
                tentative_pushes += any(not w.is_final for w in got)
                finals += [w for w in got if w.is_final]
            finals += live.finish()
        self.assertEqual(" ".join(w.text for w in finals), WHISPER_LIVE_KENNEDY)
        self.assertGreater(tentative_pushes, 0)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            self.transcriber.transcribe([0.0] * 100, 0)
        with self.assertRaises(KjarniException):
            self.transcriber.transcribe_file("/no/such/file.wav")


#: whisper-small's final words with the Kennedy clip pushed 20 ms at a time.
WHISPER_LIVE_KENNEDY = "And so, my fellow Americans. ask not. what your country can do for you. ask what you can do for your country."

KENNEDY = ("And so, my fellow Americans, ask not what your country can do for you. "
           "Ask what you can do for your country.")


def _wav_samples(path):
    """A 16-bit mono WAV as floats in -1..1, and its rate."""
    with wave.open(str(path)) as w:
        pcm = array.array("h", w.readframes(w.getnframes()))
        return [s / 32768.0 for s in pcm], w.getframerate()


@heavy
class LiveTranscriptionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.transcriber = Transcriber("kyutai-stt-1b-en-fr", quiet=True)

    def test_pushed_audio_gives_words_as_it_goes(self):
        samples, rate = _wav_samples(SPEECH_WAV)
        block = rate // 50
        words, pushes_with_words = [], 0
        with self.transcriber.live(rate) as live:
            for i in range(0, len(samples), block):
                got = live.push(array.array("f", samples[i:i + block]))
                pushes_with_words += bool(got)
                words += got
            words += live.finish()
            with self.assertRaises(KjarniException):
                live.push([0.0] * 10)
        self.assertEqual(" ".join(w.text for w in words), KENNEDY)
        self.assertIsInstance(words[0], LiveWord)
        self.assertGreater(pushes_with_words, 5)
        self.assertEqual([w.start for w in words], sorted(w.start for w in words))

    def test_speakers_label_each_final_word(self):
        # One voice: every final word is speaker 0, and words wait as not final
        # until the speaker model has heard them.
        transcriber = Transcriber("kyutai-stt-1b-en-fr", quiet=True, speakers=True)
        samples, rate = _wav_samples(SPEECH_WAV)
        block = rate // 50
        finals, waiting = [], 0
        with transcriber.live(rate) as live:
            for i in range(0, len(samples), block):
                got = live.push(array.array("f", samples[i:i + block]))
                waiting += sum(not w.is_final for w in got)
                finals += [w for w in got if w.is_final]
            finals += live.finish()
        self.assertEqual(" ".join(w.text for w in finals), KENNEDY)
        self.assertEqual({w.speaker for w in finals}, {0})
        self.assertGreater(waiting, 0)

    def test_captions_come_translated(self):
        samples, rate = _wav_samples(SPEECH_WAV)
        block = rate // 50
        captions = []
        with self.transcriber.live(rate) as live:
            translator = Translator(model="opus-mt-en-de", quiet=True)
            with self.assertRaises(KjarniException):
                live.translate(translator, "en", "xx")
            live.translate(translator, "en", "de")
            # The session keeps the model.
            del translator
            for i in range(0, len(samples), block):
                live.push(array.array("f", samples[i:i + block]))
                captions += live.captions()
            live.finish()
            captions += live.captions()
        self.assertEqual(len(captions), 2)
        self.assertEqual(" ".join(c.text for c in captions), KENNEDY)
        self.assertIn("Land", " ".join(c.translation for c in captions))
        self.assertTrue(all(c.speaker is None and c.start <= c.end for c in captions))

    def test_closed_and_bad_input(self):
        with self.assertRaises(ValueError):
            self.transcriber.live(0)
        live = self.transcriber.live(16000)
        live.close()
        live.close()
        with self.assertRaises(ValueError):
            live.push([0.0])


@heavy
class ImageIndexTest(unittest.TestCase):
    CASES = [
        ("a sandy beach under a blue sky", "beach_holiday"),
        ("a dense green forest with trees", "deep_forest"),
        ("a red car", "red_car"),
        ("a snowy mountain peak", "snowy_mountain"),
    ]

    @classmethod
    def setUpClass(cls):
        cls.index = ImageIndex()
        cls.report = cls.index.add_directory(PHOTOS)

    def test_scan(self):
        self.assertGreaterEqual(self.report.added, 4)
        self.assertEqual(self.report.skipped, 0)
        self.assertEqual(len(self.index), self.report.added)

    def test_descriptions_find_the_right_photo(self):
        for query, expected in self.CASES:
            with self.subTest(query=query):
                hits = self.index.search(query, top_k=2)
                self.assertEqual(len(hits), 2)
                self.assertIn(expected, hits[0].path)

    def test_save_and_load(self):
        with TempDir() as d:
            saved = d / "photos.idx"
            self.index.save(saved)
            restored = ImageIndex()
            self.assertEqual(restored.load(saved), len(self.index))
            self.assertIn("red_car", restored.search("a red car", 1)[0].path)

    def test_missing_photo(self):
        with self.assertRaises(KjarniException):
            self.index.add("/no/such/photo.jpg")


if __name__ == "__main__":
    unittest.main()


#: Qwen3-ASR's transcript of speech.wav, as the Rust test pins it.
QWEN3_ASR_KENNEDY = (
    "And so, my fellow Americans, ask not what your country can do for you; "
    "ask what you can do for your country."
)


@heavy
class Qwen3AsrTest(unittest.TestCase):
    def test_transcribes_by_name_and_reports_the_language(self):
        t = Transcriber("qwen3-asr-0.6b", quiet=True).transcribe_file(SPEECH_WAV)
        self.assertEqual(t.text, QWEN3_ASR_KENNEDY)
        self.assertEqual(t.language, "en")


class Qwen3AsrSettingsTest(unittest.TestCase):
    def test_translation_and_an_unknown_language_are_refused(self):
        # Refused before anything downloads.
        for kwargs in ({"translate": True}, {"language": "is"}):
            with self.assertRaisesRegex(KjarniException, "Qwen3-ASR"):
                Transcriber("qwen3-asr-0.6b", quiet=True, **kwargs)
