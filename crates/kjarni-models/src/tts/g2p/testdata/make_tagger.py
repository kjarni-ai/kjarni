"""Writes spaCy's English part-of-speech tagger, the one misaki reads
heteronyms by, as one safetensors file for tagger.rs, and the tags it gives
the sentences in misaki.json, for tagger.rs's tests.

    python make_tagger.py OUT_DIR   # with spacy 3.8 and en_core_web_sm 3.8.0

OUT_DIR/tagger_en.safetensors holds en_core_web_sm's `tok2vec` and `tagger`
weights (MIT), with the tags, the norm table, the tokenizer's exceptions and
spaCy's symbol ids in its metadata. spacy_tags.json, written here, has each
sentence's tokens with their tags and norms.
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import spacy
from safetensors.numpy import save_file
from spacy.attrs import NORM, ORTH
from spacy.lang.norm_exceptions import BASE_NORMS
from spacy.symbols import IDS

nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
tok2vec = nlp.get_pipe("tok2vec").model
tagger = nlp.get_pipe("tagger")


def find(model, name, out):
    if model.name == name:
        out.append(model)
    for layer in model.layers:
        find(layer, name, out)
    return out


tensors = {}
for k, h in enumerate(find(tok2vec, "hashembed", [])):
    assert h.attrs["column"] == k
    tensors[f"embed.{k}"] = h.get_param("E")
    tensors[f"embed.{k}.seed"] = np.array([h.attrs["seed"]], dtype=np.uint32)
for k, (m, n) in enumerate(zip(find(tok2vec, "maxout", []), find(tok2vec, "layernorm", []))):
    tensors[f"maxout.{k}.weight"] = m.get_param("W")
    tensors[f"maxout.{k}.bias"] = m.get_param("b")
    tensors[f"norm.{k}.weight"] = n.get_param("G")
    tensors[f"norm.{k}.bias"] = n.get_param("b")
softmax = find(tagger.model, "softmax", [])[0]
tensors["softmax.weight"] = softmax.get_param("W")
tensors["softmax.bias"] = softmax.get_param("b")
tensors = {k: np.ascontiguousarray(v) for k, v in tensors.items()}

# A norm is the table's for the word as written (keyed by its hash), else
# spaCy's base norm for it, else the word in lower case.
norms = nlp.vocab.lookups.get_table("lexeme_norm")
exceptions = {
    key: [[piece[ORTH], piece.get(NORM, "")] for piece in pieces]
    for key, pieces in nlp.tokenizer.rules.items()
}
metadata = {
    "source": f"en_core_web_sm {version('en_core_web_sm')}, spacy {version('spacy')}",
    "license": "MIT",
    "tags": json.dumps(list(tagger.labels)),
    "norms": json.dumps({str(k): v for k, v in norms.items()}),
    "base_norms": json.dumps(BASE_NORMS, ensure_ascii=False),
    "exceptions": json.dumps(exceptions, ensure_ascii=False),
    "symbols": json.dumps(IDS, ensure_ascii=False),
    "attrs": "NORM PREFIX SUFFIX SHAPE SPACY IS_SPACE",
    "padding": "4",
}
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
save_file(tensors, out / "tagger_en.safetensors", metadata=metadata)

misaki = json.load(open(Path(__file__).with_name("misaki.json")))
sentences = {}
for part in ("sentences", "held_out", "heteronyms"):
    sentences[part] = []
    for s in misaki[part]:
        doc = nlp(s["text"])
        sentences[part].append(
            {"text": s["text"], "tokens": [[t.text, t.whitespace_, t.tag_, t.norm_] for t in doc]}
        )
versions = {"spacy": version("spacy"), "en_core_web_sm": version("en_core_web_sm")}
with open(Path(__file__).with_name("spacy_tags.json"), "w") as f:
    # One sentence to a line.
    f.write('{"versions": ' + json.dumps(versions))
    for part, cases in sentences.items():
        f.write(f',\n"{part}": [\n')
        f.write(",\n".join(json.dumps(c, ensure_ascii=False) for c in cases))
        f.write("\n]")
    f.write("}\n")
