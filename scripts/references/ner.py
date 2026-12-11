"""Reference for crates/kjarni-models/tests/token_classifier_parity.rs: per-token
logits and the entities pipeline("ner") returns with each aggregation strategy.

usage: python ner.py WORK_DIR   (writes tests/golden/ner.json)
"""
import os, sys, warnings
import torch
warnings.filterwarnings("ignore")
import transformers
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline
from _common import assemble, snapshot, write

FILES = ["config.json", "model.safetensors", "vocab.txt", "vocab.json", "merges.txt",
         "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"]
MODELS = {
    "icebert-ner": "vesteinn/IceBERT-ner",
    "bert-base-ner": "dslim/bert-base-NER",
    "distilbert-multilingual-ner": "Davlan/distilbert-base-multilingual-cased-ner-hrl",
}
TEXTS = {
    "icebert-ner": [
        "Þórður Jónsson fór til Akureyrar á mánudaginn með Ægi frá Landspítalanum.",
        "Miðeind ehf. var stofnuð árið 2013 og er í Reykjavík.",
        "Guðrún keypti hlutabréf í Íslandsbanka fyrir 5 milljónir króna 3. mars 2024.",
    ],
    "bert-base-ner": [
        "My name is Wolfgang and I live in Berlin.",
        "Sarah Connor met Apple's CEO in San Francisco on Tuesday.",
        "The European Union fined Google, and Angela Merkel commented from Brussels.",
    ],
    "distilbert-multilingual-ner": [
        "Angela Merkel besuchte Paris und traf Emmanuel Macron.",
        "Nader Jokhadar had given Syria the lead with a well-struck header.",
        "Þórður Jónsson býr í Reykjavík.",
    ],
}
out = {"transformers": transformers.__version__, "models": {}}
root = os.path.abspath(os.path.join(sys.argv[1], "ner"))
for name, repo in MODELS.items():
    d = assemble(os.path.join(root, name), [snapshot(repo, FILES)], skip=())
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForTokenClassification.from_pretrained(d).eval()
    ner = {s: pipeline("ner", model=model, tokenizer=tok, aggregation_strategy=s)
           for s in ("simple", "first", "max", "average")}
    cases = []
    for t in TEXTS[name]:
        enc = tok(t, return_tensors="pt")
        with torch.no_grad(): logits = model(**enc).logits[0]
        cases.append({
            "text": t,
            "ids": enc["input_ids"][0].tolist(),
            "logits": logits.tolist(),
            "entities": {s: [{"label": e["entity_group"], "score": float(e["score"]),
                              "start": e["start"], "end": e["end"], "word": e["word"]} for e in p(t)]
                         for s, p in ner.items()},
        })
    out["models"][name] = {"dir": d, "cases": cases}
    print(name, [[(e["label"], t["text"][e["start"]:e["end"]]) for e in t["entities"]["simple"]] for t in cases], file=sys.stderr)
write("ner", out)