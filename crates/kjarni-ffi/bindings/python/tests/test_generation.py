import json
import unittest

from _support import heavy
from kjarni import Chat, Grammar, Summarizer, Translator, Pronouncer, KjarniException
from kjarni._ffi import KjarniError

ARTICLE = (
    "The city council voted on Tuesday to approve a new public library in the "
    "downtown district. The library will include a children's wing, a maker space "
    "with 3D printers, and a cafe. Construction is expected to begin next spring and "
    "take about eighteen months. Council members said the project would be funded "
    "through a combination of municipal bonds and private donations. Several "
    "residents spoke in favour of the plan at the meeting, citing the lack of quiet "
    "study spaces in the area. A small group opposed it, arguing the money would be "
    "better spent on road repairs. The mayor said the library would become a "
    "cornerstone of the community and help revitalise the downtown area, which has "
    "seen several businesses close over the past few years."
)


class ChatPlacementTest(unittest.TestCase):
    """The placement fields' place in the C struct; no model needed."""

    def test_layout_matches_the_c_struct(self):
        import ctypes
        from kjarni.chat import KjarniChatConfig
        self.assertEqual(ctypes.sizeof(KjarniChatConfig), 64)
        self.assertEqual(KjarniChatConfig.cpu_moe.offset, 52)
        self.assertEqual(KjarniChatConfig.n_cpu_moe.offset, 56)
        self.assertEqual(KjarniChatConfig.cpu_embeddings.offset, 60)

    def test_defaults_keep_everything_on_the_device(self):
        from kjarni._ffi import _lib
        c = _lib.kjarni_chat_config_default()
        self.assertEqual((c.cpu_moe, c.n_cpu_moe, c.cpu_embeddings), (0, 0, 0))


class GenerationSeedTest(unittest.TestCase):
    """The seed's place in the C struct and its conversion; no model needed."""

    def test_layout_matches_the_c_struct(self):
        import ctypes
        from kjarni.chat import KjarniGenerationConfig
        self.assertEqual(ctypes.sizeof(KjarniGenerationConfig), 56)
        self.assertEqual(KjarniGenerationConfig.seed.offset, 32)

    def test_default_draws_a_fresh_seed(self):
        from kjarni._ffi import _lib
        self.assertEqual(_lib.kjarni_generation_config_default().seed, -1)

    def test_a_seed_reaches_the_config(self):
        from kjarni.chat import _generation_config
        self.assertIsNone(_generation_config(None, None, None, None, None, None, None, None))
        cfg = _generation_config(None, None, None, None, None, None, None, 1234)._obj
        self.assertEqual(cfg.seed, 1234)
        self.assertEqual(cfg.do_sample, -1)
        with self.assertRaises(ValueError):
            _generation_config(None, None, None, None, None, None, None, -1)


class OutputFormatTest(unittest.TestCase):
    """The output format's place in the C struct and its conversion; no model needed."""

    def test_layout_matches_the_c_struct(self):
        from kjarni.chat import KjarniGenerationConfig
        self.assertEqual(KjarniGenerationConfig.output_format.offset, 40)
        self.assertEqual(KjarniGenerationConfig.output_spec.offset, 48)

    def test_each_format_reaches_the_config(self):
        from kjarni.chat import _generation_config
        none = (None,) * 8
        for given, format, spec in [
            ("json", 1, None),
            ({"type": "array"}, 2, b'{"type": "array"}'),
            (Grammar('start: "yes"'), 3, b'start: "yes"'),
        ]:
            cfg = _generation_config(*none, given)._obj
            self.assertEqual((cfg.output_format, cfg.output_spec), (format, spec))
        plain = _generation_config(*none[:-1], 7)._obj
        self.assertEqual((plain.output_format, plain.output_spec), (0, None))
        for wrong in ["yaml", 3]:
            with self.assertRaises(ValueError):
                _generation_config(*none, wrong)


@heavy
class SummarizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summarizer = Summarizer(quiet=True)

    def test_summarizes_an_article(self):
        summary = self.summarizer.summarize(ARTICLE)
        self.assertTrue(summary.strip())
        self.assertLess(len(summary), len(ARTICLE))

    def test_unknown_model_fails(self):
        with self.assertRaises(KjarniException) as e:
            Summarizer(model="no-such-model", quiet=True)
        self.assertEqual(e.exception.code, KjarniError.MODEL_NOT_FOUND)


@heavy
class TranslatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.translator = Translator(source="en", target="de", quiet=True)

    def test_default_languages(self):
        self.assertIn("haus", self.translator.translate("The house is small.").lower())

    def test_english_to_german_picks_a_real_translation_model(self):
        self.assertEqual(self.translator.translate("Where is the station?"), "Wo ist der Bahnhof?")

    def test_languages_per_call(self):
        out = self.translator.translate("The house is small.", source="English", target="German")
        self.assertIn("haus", out.lower())

    def test_no_languages_is_invalid_config(self):
        bare = Translator(quiet=True)
        with self.assertRaises(KjarniException) as e:
            bare.translate("hello")
        self.assertEqual(e.exception.code, KjarniError.INVALID_CONFIG)


@heavy
class PronouncerTest(unittest.TestCase):
    """Expected IPA is transformers' greedy output on the same checkpoint."""

    @classmethod
    def setUpClass(cls):
        cls.pronouncer = Pronouncer(quiet=True)

    def test_pronounces_a_word(self):
        self.assertEqual(self.pronouncer.pronounce("barbecued", "eng-us"), "ˈbɑɹbɪkˌjud")

    def test_a_batch_is_each_word_alone(self):
        self.assertEqual(
            self.pronouncer.pronounce_batch(["þjóðvegur", "Reykjavík"], "ice"),
            ["θjouðvɛːɣʏr", "reiːcaviːk"])
        self.assertEqual(self.pronouncer.pronounce_batch([], "ice"), [])

    def test_an_empty_language_is_invalid_config(self):
        with self.assertRaises(KjarniException) as e:
            self.pronouncer.pronounce("barbecued", "")
        self.assertEqual(e.exception.code, KjarniError.INVALID_CONFIG)

    def test_a_model_that_is_not_g2p_fails(self):
        with self.assertRaises(KjarniException) as e:
            Pronouncer(model="flan-t5-base", quiet=True)
        self.assertEqual(e.exception.code, KjarniError.INVALID_CONFIG)


@heavy
class ChatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chat = Chat("qwen2.5-0.5b-instruct", quiet=True)

    def test_send(self):
        reply = self.chat.send("What is the capital of France? Answer in one word.",
                               do_sample=False, max_new_tokens=16)
        self.assertIn("paris", reply.lower())

    def test_a_reply_is_held_to_a_schema(self):
        schema = {
            "type": "object",
            "properties": {"city": {"type": "string", "maxLength": 20}, "country": {"enum": ["France", "Spain"]}},
            "required": ["city", "country"],
            "additionalProperties": False,
        }
        ask = "Tell me about the capital of France in a sentence."
        options = dict(do_sample=False, max_new_tokens=60, output_format=schema)
        sent = self.chat.send(ask, **options)
        self.assertEqual(json.loads(sent)["country"], "France")
        self.assertEqual(self.chat.stream(ask, **options), sent)
        for reply in [
            self.chat.send_with_history([], ask, **options),
            self.chat.stream_with_history([], ask, **options),
            self.chat.conversation().send(ask, **options),
            self.chat.conversation().stream(ask, **options),
        ]:
            self.assertEqual(set(json.loads(reply)), {"city", "country"})

    def test_a_reply_is_held_to_a_grammar_or_any_json(self):
        reply = self.chat.send("Is Paris in France?", output_format=Grammar('start: "yes" | "no"'))
        self.assertIn(reply, ["yes", "no"])
        reply = self.chat.send("Describe Paris.", do_sample=False, max_new_tokens=120, output_format="json")
        self.assertIsInstance(json.loads(reply), dict)

    def test_an_invalid_schema_is_refused(self):
        with self.assertRaises(KjarniException) as e:
            self.chat.send("Hi", output_format={"type": "nonsense"})
        self.assertEqual(e.exception.code, KjarniError.INVALID_CONFIG)
        self.assertIn("nonsense", str(e.exception))

    def test_stream_matches_send(self):
        prompt = "Name a primary colour. One word."
        sent = self.chat.send(prompt, do_sample=False, max_new_tokens=8)
        tokens = []
        streamed = self.chat.stream(prompt, tokens.append, do_sample=False, max_new_tokens=8)
        self.assertGreater(len(tokens), 0)
        self.assertEqual(streamed, "".join(tokens))
        self.assertEqual(streamed.strip(), sent.strip())

    def test_stream_stops_when_callback_returns_false(self):
        tokens = []
        self.chat.stream("Count from one to fifty.", lambda t: tokens.append(t) or len(tokens) < 3,
                         do_sample=False, max_new_tokens=64)
        self.assertEqual(len(tokens), 3)

    def test_callback_exception_propagates(self):
        def boom(_):
            raise RuntimeError("from the callback")
        with self.assertRaisesRegex(RuntimeError, "from the callback"):
            self.chat.stream("Hello", boom, max_new_tokens=8)

    def test_history(self):
        history = [("user", "My name is Anna."), ("assistant", "Nice to meet you, Anna.")]
        reply = self.chat.send_with_history(history, "What is my name?", do_sample=False, max_new_tokens=16)
        self.assertIn("anna", reply.lower())
        with self.assertRaises(ValueError):
            self.chat.send_with_history([("narrator", "x")], "hi")

    def test_conversation_keeps_history(self):
        convo = self.chat.conversation()
        convo.send("Remember this: the secret word is banana.", do_sample=False, max_new_tokens=24)
        self.assertGreaterEqual(len(convo), 2)
        reply = convo.send("What is the secret word?", do_sample=False, max_new_tokens=24)
        self.assertIn("banana", reply.lower())
        # The stateless call has no history, so the word is not there to recall.
        self.assertNotIn("banana", self.chat.send("What is the secret word?", do_sample=False,
                                                  max_new_tokens=24).lower())
        convo.clear()
        self.assertLessEqual(len(convo), 1)

    def test_metadata(self):
        self.assertTrue(self.chat.model_name)
        self.assertGreater(self.chat.context_size, 0)

    def test_count_tokens(self):
        # transformers' tokenizer gives 5 ids for this text.
        self.assertEqual(self.chat.count_tokens("The capital of Iceland is"), 5)

    def test_quantized_weights(self):
        q = Chat("qwen2.5-0.5b-instruct", quantized=True, quiet=True)
        reply = q.send("What is the capital of France? Answer in one word.", do_sample=False, max_new_tokens=16)
        self.assertIn("paris", reply.lower())

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            Chat("qwen2.5-0.5b-instruct", mode="sleepy")


@heavy
class WeightsTest(unittest.TestCase):
    def test_a_chat_says_what_it_runs_and_falls_back_to_the_cpu(self):
        # One byte of free VRAM: the chat runs on the CPU and says why.
        chat = Chat("qwen2.5-0.5b-instruct-gguf", device="gpu", quiet=True, fallback=True, free_memory=1)
        self.assertEqual(chat.weights_name, "qwen2.5-0.5b-instruct-gguf")
        self.assertEqual(chat.weights_precision, "Q4_K_M")
        self.assertTrue(chat.is_gguf)
        self.assertFalse(chat.on_gpu)
        self.assertTrue(chat.fallback_reason.endswith("running on the CPU, which is slower"), chat.fallback_reason)


if __name__ == "__main__":
    unittest.main()
