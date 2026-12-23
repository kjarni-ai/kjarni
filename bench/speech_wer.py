"""Word error rate of Kjarni's speech models per language, on FLEURS.

Each model transcribes CLIPS sentences of each language's FLEURS test split,
one recording of each, through `kjarni serve`, so it loads once. Reference and transcript are
normalised the same way for every model, as Whisper's evaluation does:
`EnglishTextNormalizer` for English, `BasicTextNormalizer` (lower case, no
punctuation or bracketed text) for the rest. The error rate is over the whole
set: all word errors over all reference words, or characters for languages
written without spaces.

    pip install jiwer "transformers==4.57.*" huggingface_hub requests soundfile
    python bench/speech_wer.py --models whisper-large-v3-turbo qwen3-asr-0.6b --gpu
    python bench/speech_wer.py --models parakeet-tdt-0.6b-v3

Results go to bench/speech_wer.json, merged with earlier runs, and the table
in bench/SPEECH_WER.md is rewritten from it. A model that refuses a language
(Parakeet and Qwen3-ASR know fewer than Whisper) is left out of that row.
FLEURS is downloaded at a pinned commit into the Hugging Face cache, about
450 MB per language, and the clips used are unpacked into WORK.
"""
import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import tarfile
import time

import jiwer
import requests
import soundfile
from huggingface_hub import hf_hub_download
from transformers.models.whisper.english_normalizer import BasicTextNormalizer, EnglishTextNormalizer

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "speech_wer.json")
TABLE = os.path.join(HERE, "SPEECH_WER.md")

FLEURS = "google/fleurs"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
# Whisper's English spelling table, which EnglishTextNormalizer takes.
NORMALIZER = ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d", "normalizer.json")

# FLEURS config -> the code the models take.
LANGUAGES = {
    "en_us": "en", "fr_fr": "fr", "de_de": "de", "es_419": "es", "da_dk": "da", "sv_se": "sv",
    "nb_no": "no", "fi_fi": "fi", "is_is": "is", "cs_cz": "cs", "pl_pl": "pl", "it_it": "it",
    "nl_nl": "nl", "pt_br": "pt", "cmn_hans_cn": "zh", "ja_jp": "ja",
}
# Scored by character: written without spaces between words.
BY_CHARACTER = {"zh", "ja"}
NAMES = {
    "en": "English", "fr": "French", "de": "German", "es": "Spanish", "da": "Danish", "sv": "Swedish",
    "no": "Norwegian", "fi": "Finnish", "is": "Icelandic", "cs": "Czech", "pl": "Polish", "it": "Italian",
    "nl": "Dutch", "pt": "Portuguese", "zh": "Chinese", "ja": "Japanese",
}


def clips(config, count, work):
    """The test clips of `count` sentences of `config`, the first by FLEURS
    id, one clip each (FLEURS has several speakers read each): (path, text)."""
    tsv = hf_hub_download(FLEURS, f"data/{config}/test.tsv", repo_type="dataset", revision=FLEURS_REVISION)
    by_sentence = {}
    with open(tsv, newline="", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            # id, file, raw transcription, normalised transcription, ...
            sentence = int(row[0])
            if sentence not in by_sentence or row[1] < by_sentence[sentence][0]:
                by_sentence[sentence] = (row[1], row[2])
    chosen = [by_sentence[k] for k in sorted(by_sentence)[:count]]
    folder = os.path.join(work, config)
    os.makedirs(folder, exist_ok=True)
    missing = {name for name, _ in chosen if not os.path.exists(os.path.join(folder, name))}
    if missing:
        archive = hf_hub_download(FLEURS, f"data/{config}/audio/test.tar.gz", repo_type="dataset",
                                  revision=FLEURS_REVISION)
        with tarfile.open(archive) as tar:
            for member in tar:
                name = os.path.basename(member.name)
                if name in missing and member.isfile():
                    with open(os.path.join(folder, name), "wb") as out:
                        out.write(tar.extractfile(member).read())
    return [(os.path.join(folder, name), text) for name, text in chosen]


def seconds(path):
    return soundfile.info(path).duration


def normalizer(language):
    if language == "en":
        with open(hf_hub_download(NORMALIZER[0], NORMALIZER[2], revision=NORMALIZER[1])) as f:
            return EnglishTextNormalizer(json.load(f))
    return BasicTextNormalizer(remove_diacritics=False, split_letters=False)


def error_rate(references, hypotheses, language):
    norm = normalizer(language)
    pairs = [(norm(r), norm(h)) for r, h in zip(references, hypotheses)]
    pairs = [(r, h) for r, h in pairs if r.strip()]
    refs, hyps = [r for r, _ in pairs], [h for _, h in pairs]
    if language in BY_CHARACTER:
        return jiwer.cer(refs, hyps)
    return jiwer.wer(refs, hyps)


class Server:
    def __init__(self, kjarni, port, gpu):
        self.url = f"http://127.0.0.1:{port}"
        cmd = [kjarni, "serve", "--port", str(port)] + (["--gpu"] if gpu else [])
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            try:
                if requests.get(self.url + "/health", timeout=2).ok:
                    return
            except requests.ConnectionError:
                pass
            time.sleep(1)
        self.close()
        sys.exit("kjarni serve did not start")

    def transcribe(self, path, model, language):
        with open(path, "rb") as f:
            r = requests.post(self.url + "/v1/audio/transcriptions",
                              files={"file": (os.path.basename(path), f)},
                              data={"model": model, "language": language}, timeout=3600)
        if r.status_code == 400:
            return None
        r.raise_for_status()
        return r.json()["text"]

    def close(self):
        self.proc.terminate()
        self.proc.wait()


def version(kjarni):
    out = subprocess.run([kjarni, "--version"], capture_output=True, text=True).stdout.strip()
    return out.split()[-1] if out else "unknown"


def write_table(results):
    models = sorted({m for lang in results["languages"].values() for m in lang})
    lines = [
        "# Speech accuracy per language",
        "",
        "Word error rate (WER, %) on the [FLEURS](https://huggingface.co/datasets/google/fleurs) test split,",
        "character error rate for Chinese and Japanese. Lower is better. Every model is given the",
        "language, and the reference and transcript are normalised the same way for every model, as",
        "Whisper's evaluation does. A blank cell is a language the model does not take.",
        "",
        "Reproduce with `bench/speech_wer.py`. Numbers on a small set are rough: a few points either way",
        "is within noise, and models with published FLEURS results were measured on the whole set with",
        "their own normalisation, so they need not match these.",
        "",
        "| Language | Clips | " + " | ".join(f"`{m}`" for m in models) + " |",
        "|---|---|" + "---|" * len(models),
    ]
    for config, lang in LANGUAGES.items():
        row = results["languages"].get(config)
        if not row:
            continue
        clips_used = max(r["clips"] for r in row.values())
        cells = []
        for m in models:
            r = row.get(m)
            cells.append("" if r is None or r.get("wer") is None else f"{100 * r['wer']:.1f}")
        lines.append(f"| {NAMES[lang]} | {clips_used} | " + " | ".join(cells) + " |")
    lines += ["", "| Model | Kjarni | Device | Date | Audio | Time |", "|---|---|---|---|---|---|"]
    for m in models:
        runs = [row[m] for row in results["languages"].values() if m in row and row[m].get("wer") is not None]
        if not runs:
            continue
        audio = sum(r["audio_secs"] for r in runs)
        took = sum(r["secs"] for r in runs)
        lines.append(f"| `{m}` | {runs[0]['kjarni']} | {runs[0]['device']} | {runs[0]['date']} | "
                     f"{audio / 60:.0f} min | {took / 60:.1f} min ({audio / took:.0f}x real time) |")
    lines.append("")
    with open(TABLE, "w") as f:
        f.write("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--languages", nargs="+", default=list(LANGUAGES)[:10], choices=list(LANGUAGES))
    p.add_argument("--clips", type=int, default=200)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--kjarni", default="kjarni", help="the kjarni binary")
    p.add_argument("--port", type=int, default=18292)
    p.add_argument("--work", default=os.path.join(HERE, ".speech_wer"), help="where clips are unpacked")
    args = p.parse_args()

    results = {"languages": {}}
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            results = json.load(f)
    kjarni_version = version(args.kjarni)
    server = Server(args.kjarni, args.port, args.gpu)
    try:
        for config in args.languages:
            language = LANGUAGES[config]
            data = clips(config, args.clips, args.work)
            audio_secs = sum(seconds(path) for path, _ in data)
            for model in args.models:
                start = time.time()
                hypotheses = []
                for path, _ in data:
                    text = server.transcribe(path, model, language)
                    if text is None:
                        break
                    hypotheses.append(text)
                secs = time.time() - start
                row = results["languages"].setdefault(config, {})
                if len(hypotheses) < len(data):
                    print(f"{config} {model}: does not take {language}", flush=True)
                    row.pop(model, None)
                    continue
                rate = error_rate([t for _, t in data], hypotheses, language)
                row[model] = {
                    "wer": rate, "clips": len(data), "audio_secs": audio_secs, "secs": secs,
                    "device": "GPU" if args.gpu else "CPU", "kjarni": kjarni_version,
                    "date": datetime.date.today().isoformat(),
                }
                print(f"{config} {model}: {100 * rate:.1f}% over {len(data)} clips in {secs:.0f} s", flush=True)
                with open(RESULTS, "w") as f:
                    json.dump(results, f, indent=1, sort_keys=True)
                write_table(results)
    finally:
        server.close()


if __name__ == "__main__":
    main()
