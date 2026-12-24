"""Reference words for tests/japanese_segmenter.rs, from nagisa 0.3.2.

    python -m venv venv && venv/bin/pip install nagisa==0.3.2
    curl -fsSLO https://huggingface.co/datasets/google/fleurs/resolve/main/data/ja_jp/dev.tsv
    venv/bin/python crates/kjarni-models/tests/japanese_segmenter_reference.py dev.tsv

Writes fixtures/japanese_segmenter.jsonl: every FLEURS ja_jp dev transcript,
as written and as normalized, and a few lines of mixed script, each with
nagisa.tagging(text).words, the split transformers' Qwen3-ASR processor gives
Qwen3-ForcedAligner for Japanese.
"""

import csv
import json
import os
import sys

import nagisa

HERE = os.path.dirname(os.path.abspath(__file__))

texts = []
for row in csv.reader(open(sys.argv[1], encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
    for text in (row[2], row[3]):
        if text not in texts:
            texts.append(text)
texts += [
    "東京都に住んでいます。",
    "iPhone 15 Proを買いました！",
    "ＡＢＣ１２３とabc123は同じですか？",
    "2026年12月24日（木）午前9時30分",
    "メールはinfo@example.comまで。",
    "　前後に空白　",
    "ｶﾀｶﾅの半角とカタカナ",
    "ｶﾞｷﾞｸﾞの濁点",
    "Kjarniで日本語の文字起こしをする",
    "oovという単語",
    "İstanbulへ行く",
    "",
]
with open(os.path.join(HERE, "fixtures", "japanese_segmenter.jsonl"), "w", encoding="utf-8") as f:
    for text in texts:
        f.write(json.dumps({"text": text, "words": nagisa.tagging(text).words}, ensure_ascii=False) + "\n")
print(len(texts), "lines")
