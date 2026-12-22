"""Reference for the Marian tests in crates/kjarni-transformers/tests/tokenizer_vocab_files.rs:
MarianTokenizer ids for hard texts, with >>code<< targets for en-ROMANCE, and
for the tokenizer.json files the registry downloads from kjarni-ai, the ids
MarianTokenizer gives for text in each model's source language.

usage: python marian.py WORK_DIR   (writes tests/golden/marian.json)
"""
import json, os, sys, warnings
from transformers import MarianTokenizer
from _common import snapshot, write
warnings.filterwarnings("ignore")
REPOS = ["Helsinki-NLP/opus-mt-en-de", "Helsinki-NLP/opus-mt-de-en", "Helsinki-NLP/opus-mt-en-ROMANCE",
         "Helsinki-NLP/opus-mt-is-en", "Helsinki-NLP/opus-mt-en-is"]
TEXTS = [
    "Hello world.", "The indigenous peoples of the Arctic.", "  leading and trailing  ", "a  b   c",
    "Line one\nLine two\ttab", "Müller sagt: Straße, Größe, Fuß.", "Þórður býr í Reykjavík og heildarlaunin hækkuðu.",
    "東京は大きい 🙂 emoji", "a | b || c", "Prices: $3.50, 12% off, 1,000,000 units!", "", " ",
    "Ich habe keine Zeit.", "Hvernig hefur þú það?", "It's a well-known fact — isn't it?", "ﬁ ligature ½ ①",
    "<unk> </s> literal", "UPPER lower MiXeD",
]
CODED = [">>fr<< Hello world.", ">>es<< How are you?", ">>it<<Hello", ">>pt<<  spaced  ", ">>ro<< Bună ziua"]
TARGET = {"de": "Ich glaube nicht, dass das stimmt.", "en": "I do not think that is right.",
          "is": "Ég held að það sé ekki rétt.", "fr": "Je ne pense pas que ce soit juste."}
out = {"models": {}}
for repo in REPOS:
    d = snapshot(repo, ["*.json", "*.spm"])
    tok = MarianTokenizer.from_pretrained(d)
    texts = TEXTS + (CODED if "ROMANCE" in repo else [])
    cases = [{"text": t, "ids": tok(t).input_ids} for t in texts]
    tgt = tok.target_lang if hasattr(tok, "target_lang") else None
    lang = {"opus-mt-en-de": "de", "opus-mt-de-en": "en", "opus-mt-is-en": "en", "opus-mt-en-is": "is", "opus-mt-en-ROMANCE": "fr"}[repo.split("/")[1]]
    tids = tok(text_target=TARGET[lang]).input_ids
    decode = {"ids": tids, "text": tok.decode(tids, skip_special_tokens=True)}
    out["models"][repo] = {"dir": d, "cases": cases, "decode": decode}
    print(repo, len(cases), file=sys.stderr)
# The registry's tokenizer.json for each Opus-MT pair, against MarianTokenizer
# on the Helsinki-NLP folder it was built from, on text in both languages.
SOURCE_TEXTS = {
    "en": ["Hello world.", "The government is responsible for it.", "It's a well-known fact, isn't it?",
           "Prices: $3.50, 12% off, 1,000,000 units!", "Dr. Smith met Ms. O'Neill in New York on 3 May.",
           "UPPER lower MiXeD", "Line one\nLine two\ttab"],
    "de": ["Die Bundesregierung ist zuständig.", "überall Größe Äpfel", "Müller sagt: Straße, Größe, Fuß.",
           "Ärger über Öl und Übermut.", "Ich habe keine Zeit.", "Das Bundesverfassungsgericht entschied am Dienstag.",
           "Wir sehen uns morgen um 8 Uhr."],
    "es": ["¿Dónde está la estación?", "El gobierno es responsable.", "Mañana vamos a la playa con los niños."],
    "fr": ["Où est la gare ?", "Le gouvernement est responsable.", "L'été dernier, nous sommes allés à Montréal."],
    "zh": ["我们明天见。", "政府负责。", "北京是中国的首都。"],
}
published = {}
for pair in ["en-de", "de-en", "en-es", "es-en", "en-fr", "fr-en", "en-zh", "zh-en"]:
    tok = MarianTokenizer.from_pretrained(snapshot(f"Helsinki-NLP/opus-mt-{pair}", ["*.json", "*.spm"]))
    d = snapshot(f"kjarni-ai/opus-mt-{pair}", ["tokenizer.json"])
    # Text in the target language too, such as German names in English
    # input, where the target-only pieces showed up. Chinese characters are
    # left out of en-zh: its source model knows none of them (see the test).
    source, target = pair.split("-")
    texts = SOURCE_TEXTS[source] + (SOURCE_TEXTS[target] if target != "zh" else [])
    published[pair] = {"dir": d, "cases": [{"text": t, "ids": tok(t).input_ids} for t in texts]}
out["published"] = published
write("marian", out)