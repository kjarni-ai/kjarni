"""Reference for the sweep in crates/kjarni-transformers/tests/tokenizer_vocab_files.rs:
token ids from transformers for model folders without tokenizer.json.

usage: python bpe_wordpiece.py WORK_DIR   (writes tests/golden/tokenizers.json)

For each folder: copy only the older tokenizer files into a temp folder, load
AutoTokenizer from it (transformers converts them), and record ids for a set
of hard texts, with and without special tokens, and for text pairs.
"""
import os, shutil, sys, tempfile, warnings
warnings.filterwarnings("ignore")
from transformers import AutoTokenizer
from _common import assemble, snapshot, write

SLOW = ["vocab.json", "merges.txt", "vocab.txt", "tokenizer_config.json",
        "special_tokens_map.json", "added_tokens.json", "config.json"]

TEXTS = [
    "Hello world",
    "Reykjavík er höfuðborg Íslands. Þórður og Ægir fóru á ströndina.",
    "THE QUICK BROWN Fox jumps over the lazy dog!!!",
    "  leading and trailing spaces  ",
    "multiple   spaces\tand\ttabs\nand\nnewlines\r\nhere",
    "Prices: $1,299.99 (20% off) — 3x faster, e-mail: a.b@c.de",
    "日本語のテキストと中文混合 text",
    "emoji 😀🎉 and symbols ©®™ ∑∫√",
    "naïve café résumé Zürich São Paulo",
    "é combining accent and zero​width",
    "a <mask> token, [MASK] token, [SEP] and </s> in text <s>",
    "x" * 150,
    "Supercalifragilisticexpialidocious antidisestablishmentarianism",
    "don't can't won't it's I'm",
    "",
    " ",
    "\u0000control\u0007chars­ soft hyphen",
    "fn main() { println!(\"{}\", 1 + 2); } // code",
]
PAIRS = [("how do I reset my password", "Click Forgot password on the sign-in page."),
         ("Hvar er Reykjavík?", "Reykjavík er á Íslandi.")]

def download(work, name, repo):
    """A folder with the repo's older tokenizer files and no tokenizer.json."""
    return assemble(os.path.join(work, "tokenizers", name), [snapshot(repo, SLOW)], skip=())

def reference(src):
    tmp = tempfile.mkdtemp()
    for f in SLOW:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), tmp)
    tok = AutoTokenizer.from_pretrained(tmp, use_fast=True)
    return {
        "files": sorted(os.listdir(tmp)),
        "class": type(tok).__name__,
        "single": [tok(t)["input_ids"] for t in TEXTS],
        "bare": [tok(t, add_special_tokens=False)["input_ids"] for t in TEXTS],
        "pairs": [tok(a, b)["input_ids"] for a, b in PAIRS],
    }

MODELS = {
    "icebert": "vesteinn/IceBERT",
    "icebert-ner": "vesteinn/IceBERT-ner",
    "twitter-roberta-sentiment": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "distilroberta-emotion": "j-hartmann/emotion-english-distilroberta-base",
    "roberta-go-emotions": "SamLowe/roberta-base-go_emotions",
    "bart-large-mnli": "facebook/bart-large-mnli",
    "distilbart-cnn": "sshleifer/distilbart-cnn-12-6",
    "gpt2": "openai-community/gpt2",
    "toxic-bert": "unitary/toxic-bert",
    "distilbert-sst2": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "bert-multilingual-sentiment": "nlptown/bert-base-multilingual-uncased-sentiment",
    "minilm-l6": "sentence-transformers/all-MiniLM-L6-v2",
    "ms-marco-minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "nomic-embed": "nomic-ai/nomic-embed-text-v1.5",
    "multilingual-sentiment": "tabularisai/multilingual-sentiment-analysis",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "bert-base-cased": "google-bert/bert-base-cased",
    "bert-multilingual-cased": "google-bert/bert-base-multilingual-cased",
}

if __name__ == "__main__":
    import transformers
    work = os.path.abspath(sys.argv[1])
    out = {"transformers": transformers.__version__, "texts": TEXTS, "pairs": PAIRS, "models": {}}
    failed = []
    for name, repo in MODELS.items():
        src = download(work, name, repo)
        try:
            out["models"][name] = {"dir": src, **reference(src)}
            print("ok", name, out["models"][name]["class"], file=sys.stderr)
        except Exception as e:
            print("FAIL", name, e, file=sys.stderr)
            failed.append(name)
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")
    write("tokenizers", out)