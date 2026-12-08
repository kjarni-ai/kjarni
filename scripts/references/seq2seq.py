"""Reference for crates/kjarni/tests/seq2seq_from_folder.rs: translation and
summaries from transformers in float32 on the CPU, under each model's own
generation config and greedy.

usage: python seq2seq.py WORK_DIR   (writes tests/golden/seq2seq.json)
"""
import json, os, sys, warnings
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from _common import snapshot, write
warnings.filterwarnings("ignore")
torch.manual_seed(0)
TOKENIZER = ["*.json", "*.spm", "*.model", "*.txt"]
def snap(repo, need):
    return snapshot(repo, TOKENIZER + [need])
ARTICLE = ("The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building, and the tallest structure in Paris. "
           "Its base is square, measuring 125 metres (410 ft) on each side. During its construction, the Eiffel Tower surpassed the Washington Monument "
           "to become the tallest man-made structure in the world, a title it held for 41 years until the Chrysler Building in New York City was finished in 1930. "
           "It was the first structure to reach a height of 300 metres. Due to the addition of a broadcasting aerial at the top of the tower in 1957, "
           "it is now taller than the Chrysler Building by 5.2 metres (17 ft). Excluding transmitters, the Eiffel Tower is the second tallest free-standing "
           "structure in France after the Millau Viaduct.")
NEWS = ("Reykjavik's city council voted on Tuesday to extend the bus network to the new harbour district, which is expected to house 4,000 residents by 2030. "
        "The plan adds two lines and raises evening frequency to every ten minutes. Opponents said the cost, estimated at 2.1 billion kronur, "
        "should be covered by the state rather than the city. The first new line is due to open next autumn.")
MODELS = [
    # (repo, file the snapshot must have, kind, [(input, from, to)], prompt prefix)
    ("Helsinki-NLP/opus-mt-en-de", "pytorch_model.bin", "translate",
     [("Where is the train station?", "en", "de"), ("The committee postponed its decision until next spring.", "English", "German"),
      ("Müller's café opens at 7:30.", "en", "de")]),
    ("Helsinki-NLP/opus-mt-de-en", "pytorch_model.bin", "translate",
     [("Ich habe heute keine Zeit.", "de", "en"), ("Die Straße ist wegen Bauarbeiten gesperrt.", "German", "English")]),
    ("Helsinki-NLP/opus-mt-en-ROMANCE", "pytorch_model.bin", "translate",
     [("The weather is nice today.", "en", "fr"), ("Where is the library?", "en", "es"), ("I would like a coffee, please.", "en", "Italian"),
      ("The children are playing in the garden.", "en", "pt"), ("Good evening, my friends.", "en", "ro")]),
    ("Helsinki-NLP/opus-mt-is-en", "pytorch_model.bin", "translate",
     [("Veðrið er gott í dag.", "is", "en"), ("Þórður býr í Reykjavík og vinnur á spítalanum.", "Icelandic", "English")]),
    ("Helsinki-NLP/opus-mt-en-is", "pytorch_model.bin", "translate",
     [("The weather is nice today.", "en", "is"), ("We are going to the swimming pool tomorrow.", "en", "is")]),
    ("google/flan-t5-base", "model.safetensors", "translate",
     [("How old are you?", "English", "German"), ("The house is wonderful.", "en", "fr")]),
    ("sshleifer/distilbart-cnn-12-6", "pytorch_model.bin", "summarize", [(ARTICLE, None, None), (NEWS, None, None)]),
    ("google/flan-t5-base", "model.safetensors", "summarize", [(NEWS, None, None)]),
]
NAMES = {"en": "English", "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese", "ro": "Romanian", "is": "Icelandic", "it": "Italian"}
out = {"transformers": __import__("transformers").__version__, "torch": torch.__version__, "models": []}
for repo, need, kind, cases in MODELS:
    d = snap(repo, need)
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForSeq2SeqLM.from_pretrained(d, torch_dtype=torch.float32).eval()
    marian = model.config.model_type == "marian"
    rows = []
    for text, src, dst in cases:
        if kind == "summarize":
            prompt = ("summarize: " + text) if model.config.model_type == "t5" else text
        elif marian:
            code = {v: k for k, v in NAMES.items()}.get(dst, dst)
            prompt = f">>{code}<< {text}" if "ROMANCE" in repo else text
        else:
            prompt = f"translate {NAMES.get(src, src)} to {NAMES.get(dst, dst)}: {text}"
        enc = tok(prompt, return_tensors="pt")
        res = {"input": text, "from": src, "to": dst, "prompt": prompt, "prompt_ids": enc.input_ids[0].tolist()}
        with torch.no_grad():
            # T5's config.json holds settings per task (summarization,
            # translation_en_to_de, ...); transformers' pipelines apply them and so
            # does Kjarni. Greedy keeps them but searches with one beam.
            task = None
            if model.config.model_type == "t5":
                code = {v: k for k, v in NAMES.items()}
                task = "summarization" if kind == "summarize" else \
                    f"translation_{code.get(src, src)}_to_{code.get(dst, dst)}"
            params = {k: v for k, v in ((model.config.task_specific_params or {}).get(task) or {}).items()
                      if k != "prefix"}
            for mode, kw in [("default", params),
                             ("greedy", {**params, "num_beams": 1, "do_sample": False})]:
                ids = model.generate(**enc, **kw)
                res[mode] = tok.decode(ids[0], skip_special_tokens=True)
        print(repo, kind, res["greedy"], "|", res["default"], file=sys.stderr)
        rows.append(res)
    out["models"].append({"repo": repo, "dir": d, "kind": kind, "cases": rows})
write("seq2seq", out)