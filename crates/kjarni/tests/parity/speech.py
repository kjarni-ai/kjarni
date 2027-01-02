"""Writes what transformers transcribes, for the registry's Whisper and
Qwen3-ASR models, from the same kjarni-ai repositories Kjarni downloads; read
by registry_speech_parity.rs.

    python speech.py [name ...]   # torch, transformers 5.25.1, soundfile

Every clip is lossless 16 kHz audio from tests/fixtures, at most 30 seconds
so both libraries decode it as one window. All but one end in a pause; that
one is cut mid-sentence, so a word starts in its last second. Decoding is
greedy, in float32 on the CPU. Whisper decodes with timestamps, as Kjarni
always does (and OpenAI's transcribe), whether or not the caller asks for
timed segments. Each file records the repository's commit, the weights'
SHA-256 and the library versions.
"""
import hashlib
import json
import os
import sys

import soundfile as sf
import torch
import transformers
from huggingface_hub import HfApi, snapshot_download
from transformers import (AutoProcessor, Qwen3ASRForConditionalGeneration,
                          WhisperForConditionalGeneration, WhisperProcessor)

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "fixtures")

MODELS = {
    "whisper-small": ("kjarni-ai/whisper-small", "whisper"),
    "whisper-large-v3": ("kjarni-ai/whisper-large-v3", "whisper"),
    "whisper-large-v3-turbo": ("kjarni-ai/whisper-large-v3-turbo", "whisper"),
    "distil-large-v3": ("kjarni-ai/distil-large-v3", "whisper"),
    "qwen3-asr-0.6b": ("kjarni-ai/Qwen3-ASR-0.6B", "qwen3-asr"),
    "qwen3-asr-1.7b": ("kjarni-ai/Qwen3-ASR-1.7B", "qwen3-asr"),
}

# name: (file, first second, last second)
CLIPS = {
    "kennedy": ("speech.wav", 0, 11),
    # 29.0 to 29.4 seconds is silence
    "two-speakers-29s": ("two_speakers.flac", 0, 29),
    # Cut mid-sentence: a word starts in the last second
    "two-speakers-30s": ("two_speakers.flac", 0, 30),
}


def clip(name):
    file, start, end = CLIPS[name]
    audio, rate = sf.read(os.path.join(FIXTURES, file), dtype="float32")
    assert rate == 16000 and audio.ndim == 1, (file, rate, audio.shape)
    return audio[start * rate:end * rate]


def fetch(repo):
    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    sha = HfApi().model_info(repo).sha
    with open(os.path.join(path, "model.safetensors"), "rb") as f:
        weights = hashlib.sha256(f.read()).hexdigest()
    return path, {"repo": repo, "commit": sha, "weights_sha256": weights}


def whisper(path):
    proc = WhisperProcessor.from_pretrained(path)
    model = WhisperForConditionalGeneration.from_pretrained(path, dtype=torch.float32).eval()
    out = {}
    for name in CLIPS:
        features = proc(clip(name), sampling_rate=16000, return_tensors="pt").input_features
        cases = {}
        for case, kwargs in {
            "en": dict(language="en", task="transcribe", return_timestamps=True),
            "detected": dict(task="transcribe", return_timestamps=True),
        }.items():
            with torch.no_grad():
                ids = model.generate(features, do_sample=False, num_beams=1, **kwargs)
            decoded = proc.decode(ids[0], skip_special_tokens=True, output_offsets=True)
            # Where the last timed segment ends. Whisper can end its window
            # before the audio does; transformers stops there, and Kjarni, as
            # OpenAI's transcribe, decodes the rest.
            reached = decoded["offsets"][-1]["timestamp"][1] if decoded["offsets"] else 0.0
            cases[case] = {"text": decoded["text"].strip(), "reached": reached}
        out[name] = cases
    return out


def qwen3_asr(path):
    proc = AutoProcessor.from_pretrained(path)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(path, dtype=torch.float32).eval()
    out = {}
    for name in CLIPS:
        inputs = proc.apply_transcription_request(audio=[clip(name)], language=None)
        prompt = inputs["input_ids"].shape[1]
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=448, do_sample=False)
        raw = proc.decode(ids[0, prompt:].tolist(), skip_special_tokens=True)
        parsed = proc.parse_output(raw)
        out[name] = {"detected": {"text": parsed["transcription"].strip(), "reached": None},
                     "language": parsed["language"]}
    return out


def main():
    names = sys.argv[1:] or list(MODELS)
    for name in names:
        repo, kind = MODELS[name]
        path, source = fetch(repo)
        result = {"whisper": whisper, "qwen3-asr": qwen3_asr}[kind](path)
        doc = {
            "model": name,
            "kind": kind,
            "source": source,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "clips": {k: {"file": f, "start": s, "end": e} for k, (f, s, e) in CLIPS.items()},
            "transcripts": result,
        }
        with open(os.path.join(HERE, f"{name}.json"), "w") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print(name, "done", json.dumps(result, ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()
