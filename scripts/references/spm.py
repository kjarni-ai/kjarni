"""Reference ids for SentencePiece tokenizers built without tokenizer.json.

For each model folder: copy it without tokenizer.json, let transformers build the
fast tokenizer from the .model file (convert_slow_tokenizer), and record ids and
offsets for TEXTS. Also records the published tokenizer.json's ids when there is one.

Reference for the SentencePiece sweep in
crates/kjarni-transformers/tests/tokenizer_vocab_files.rs, which reads the same
model folders.

usage: python spm.py WORK_DIR   (writes tests/golden/spm.json)
"""
import hashlib, json, os, shutil, sys, tempfile, warnings
warnings.filterwarnings("ignore")
import transformers
from transformers import AutoTokenizer
from tokenizers import Tokenizer

from _common import assemble, snapshot, write

REPOS = {
    "xlm-roberta-base": "FacebookAI/xlm-roberta-base",
    "xlmr-large-ner": "Davlan/xlm-roberta-large-ner-hrl",
    "multilingual-e5-small": "intfloat/multilingual-e5-small",
    "bge-m3": "BAAI/bge-m3",
    "paraphrase-multilingual-minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "camembert-base": "almanach/camembert-base",
    "flan-t5-base": "google/flan-t5-base",
    "t5-small": "google-t5/t5-small",
    "mt5-small": "google/mt5-small",
    "tinyllama-chat": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral-7b-v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
    "mistral-7b-v0.1": "mistralai/Mistral-7B-Instruct-v0.1",
    "phi-3.5-mini": "microsoft/Phi-3.5-mini-instruct",
    "phi-3-mini-4k": "microsoft/Phi-3-mini-4k-instruct",
}
FILES = ["*.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "added_tokens.json", "config.json", "chat_template.jinja", "generation_config.json"]


def fetch(models):
    """One folder per repo holding its tokenizer files, tokenizer.json included,
    since the sweep compares against the published one too."""
    shutil.rmtree(models, ignore_errors=True)
    os.makedirs(models)
    return {name: assemble(os.path.join(models, name), [snapshot(repo, FILES)], skip=())
            for name, repo in REPOS.items()}


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(value):
    """The tokenizer's JSON with its large parts replaced by fingerprints, so
    the golden file stays small: a Unigram vocab by its length, a hash of its
    pieces, the sum of its scores and every 64th entry; a BPE or WordPiece
    vocab and the merges by length and hash; any string over 4096 characters
    (a normalizer's precompiled charsmap) by its hash.
    `fingerprint` in tokenizer_vocab_files.rs computes the same."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k == "vocab" and isinstance(v, list):
                step = max(1, len(v) // 64)
                out[k] = {"len": len(v), "pieces_sha256": sha256("\n".join(p for p, _ in v)),
                          "score_sum": sum(sc for _, sc in v), "sample": v[::step]}
            elif k == "vocab" and isinstance(v, dict):
                lines = "\n".join(f"{p}\t{i}" for p, i in sorted(v.items(), key=lambda e: e[1]))
                out[k] = {"len": len(v), "sha256": sha256(lines)}
            elif k == "merges" and isinstance(v, list):
                lines = "\n".join(m if isinstance(m, str) else " ".join(m) for m in v)
                out[k] = {"len": len(v), "sha256": sha256(lines)}
            else:
                out[k] = fingerprint(v)
        return out
    if isinstance(value, list):
        return [fingerprint(v) for v in value]
    if isinstance(value, str) and len(value) > 4096:
        return {"sha256": sha256(value)}
    return value

TEXTS = [
    "Hello world!",
    "Þórður Jónsson býr í Reykjavík og vinnur hjá Landspítalanum.",
    "  leading and   multiple   spaces  ",
    "Tabs\tand\nnewlines\r\nhere",
    "Ｆｕｌｌｗｉｄｔｈ ＡＢＣ １２３ and ﬁ ligature ½",
    "東京は日本の首都です。北京欢迎你",
    "Emoji 🎉🚀 and ZWJ 👩‍👩‍👧 family",
    "Special <mask> and </s> and <s> and <unk> and <pad> inside",
    "T5 sentinel <extra_id_0> and <extra_id_99> here",
    "Llama [INST] tags [/INST] <|user|> <|assistant|> <|end|>",
    "café naïve résumé Ångström straße",
    "1,000,000.50 and 3.14159 and 2,5",
    "",
    " ",
    "a",
    "ŝ ǅ Ǆ İstanbul",
    " non-breaking em space​zero width",
    "x" * 300,
]
PAIR = ("Is this the question?", "And this the answer.")

def enc(tok, text, special):
    e = tok(text, add_special_tokens=special, return_offsets_mapping=True)
    return {"ids": e["input_ids"], "offsets": [list(o) for o in e["offset_mapping"]]}

def main(folders):
    result = {"transformers": transformers.__version__, "models": {}, "folders": {}}
    for name, src in sorted(folders.items()):
        result["folders"][name] = src
        tmp = tempfile.mkdtemp()
        for f in os.listdir(src):
            if f != "tokenizer.json":
                shutil.copy(os.path.join(src, f), tmp)
        try:
            tok = AutoTokenizer.from_pretrained(tmp, use_fast=True)
        except Exception as e:
            result["models"][name] = {"error": f"{type(e).__name__}: {e}"[:300]}
            print(name, "ERROR", e); continue
        entry = {
            "class": type(tok).__name__,
            "backend": fingerprint(json.loads(tok.backend_tokenizer.to_str())),
            "with_special": [enc(tok, t, True) for t in TEXTS],
            "without_special": [enc(tok, t, False) for t in TEXTS],
            "pair": tok(*PAIR)["input_ids"],
        }
        pub = os.path.join(src, "tokenizer.json")
        if os.path.exists(pub):
            p = Tokenizer.from_file(pub)
            entry["published_with_special"] = [p.encode(t, add_special_tokens=True).ids for t in TEXTS]
        result["models"][name] = entry
        print(name, entry["class"], len(entry["backend"]["model"].get("vocab", [])))
        shutil.rmtree(tmp)
    result["texts"] = TEXTS
    result["pair"] = PAIR
    write("spm", result)

if __name__ == "__main__":
    main(fetch(os.path.join(os.path.abspath(sys.argv[1]), "spm")))