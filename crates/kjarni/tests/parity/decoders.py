"""Writes what PyTorch computes for every chat and text-generation model in
Kjarni's registry, for tests/registry_decoder_parity.rs. One JSON file per
model, `decoder-<name>.json`.

    python decoders.py                    # every model that fits in memory
    python decoders.py qwen3.5-0.8b gpt2

Needs torch, transformers 5.25.1 and huggingface_hub. Each model comes from
the kjarni-ai repository Kjarni downloads it from, in float32 on the CPU; the
file records the commit, the SHA-256 of each weights file and the library
versions.

For each prompt it records:

- the token ids transformers' tokenizer gives (a chat prompt is rendered with
  the model's chat template first, then tokenized without special tokens);
- the logits after the prompt: the 20 largest, and 32 fixed ids spread over
  the vocabulary, so the tail is checked as well as the top;
- greedy decoding, up to 32 tokens or an end token: each token, its logit,
  and how far it was ahead of the second choice. The loop is written out with
  the KV cache, so no generation setting (repetition penalty, forced tokens)
  changes the argmax.

The margin is what the near-tie rule reads: where Kjarni picks a different
token, the test fails only if transformers' choice was clearly ahead.
"""
import json
import os
import sys

import torch
import transformers
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))

# name: (repository, has a chat template)
MODELS = {
    "qwen2.5-0.5b-instruct": ("kjarni-ai/Qwen2.5-0.5B-Instruct", True),
    "qwen2.5-1.5b-instruct": ("kjarni-ai/Qwen2.5-1.5B-Instruct", True),
    "qwen3.5-0.8b": ("kjarni-ai/Qwen3.5-0.8B", True),
    "qwen3.5-2b": ("kjarni-ai/Qwen3.5-2B", True),
    "qwen3.5-4b": ("kjarni-ai/Qwen3.5-4B", True),
    "qwen3.5-9b": ("kjarni-ai/Qwen3.5-9B", True),
    "llama3.2-1b-instruct": ("kjarni-ai/Llama-3.2-1B-Instruct", True),
    "llama3.2-3b-instruct": ("kjarni-ai/Llama-3.2-3B-Instruct", True),
    "phi3.5-mini-instruct": ("kjarni-ai/Phi-3.5-mini-instruct", True),
    "mistral-7b-instruct": ("kjarni-ai/Mistral-7B-Instruct-v0.3", True),
    "llama3.1-8b-instruct": ("kjarni-ai/Llama-3.1-8B-Instruct", True),
    "deepseek-r1-8b": ("kjarni-ai/DeepSeek-R1-Distill-Llama-8B", True),
    "distilgpt2": ("kjarni-ai/distilgpt2", False),
    "gpt2": ("kjarni-ai/gpt2", False),
}

RAW_PROMPTS = [
    "The capital of Iceland is",
    "Glaciers form where more snow falls in winter than melts in summer. Over "
    "many years the snow is pressed into firn and then into dense ice, which "
    "begins to flow under its own weight. A glacier moves slowly, often less "
    "than a metre a day, but it carries rock and gravel with it and carves "
    "deep valleys into the land. When the climate warms, the glacier retreats "
    "and leaves behind",
]

CHAT = [{"role": "user", "content": "Write a short poem about glaciers."}]

STEPS = 32
TOP = 20
PROBES = 32


def fetch(repo):
    path = snapshot_download(repo, allow_patterns=[
        "*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.tiktoken"])
    info = HfApi().model_info(repo, files_metadata=True)
    weights = {s.rfilename: s.lfs.sha256 for s in info.siblings
               if s.rfilename.endswith(".safetensors") and s.lfs}
    return path, {"repo": repo, "commit": info.sha, "weights_sha256": weights}


def load(path):
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    except ValueError:
        # Qwen 3.5 checkpoints are image-text-to-text; the text half is what
        # Kjarni runs, and it takes input_ids alone.
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32)


def end_tokens(model, tok):
    ids = model.generation_config.eos_token_id
    ids = ids if isinstance(ids, list) else [ids] if ids is not None else []
    if tok.eos_token_id is not None:
        ids.append(tok.eos_token_id)
    return sorted(set(ids))


@torch.no_grad()
def run(model, ids, ends):
    vocab = model.get_output_embeddings().weight.shape[0]
    probes = [(i * 7919 + 13) % vocab for i in range(PROBES)]
    out = model(torch.tensor([ids]), use_cache=True)
    logits = out.logits[0, -1].float()
    top = torch.topk(logits, TOP)
    first = {
        "top": [{"id": int(i), "logit": float(v)} for v, i in zip(top.values, top.indices)],
        "probes": [{"id": p, "logit": float(logits[p])} for p in probes],
    }
    steps = []
    past = out.past_key_values
    for _ in range(STEPS):
        two = torch.topk(logits, 2)
        token = int(two.indices[0])
        steps.append({"token": token, "logit": float(two.values[0]),
                      "margin": float(two.values[0] - two.values[1])})
        if token in ends:
            break
        out = model(torch.tensor([[token]]), past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1].float()
    return first, steps


def main():
    names = sys.argv[1:] or list(MODELS)
    torch.manual_seed(0)
    for name in names:
        repo, chat = MODELS[name]
        path, source = fetch(repo)
        tok = AutoTokenizer.from_pretrained(path)
        model = load(path).eval()
        ends = end_tokens(model, tok)
        prompts = []
        for text in RAW_PROMPTS:
            ids = tok(text).input_ids
            first, steps = run(model, ids, ends)
            prompts.append({"kind": "raw", "text": text, "ids": ids, **first,
                            "greedy": steps,
                            "greedy_text": tok.decode([s["token"] for s in steps])})
        if chat and tok.chat_template:
            text = tok.apply_chat_template(CHAT, tokenize=False, add_generation_prompt=True)
            ids = tok(text, add_special_tokens=False).input_ids
            first, steps = run(model, ids, ends)
            prompts.append({"kind": "chat", "messages": CHAT, "text": text, "ids": ids,
                            **first, "greedy": steps,
                            "greedy_text": tok.decode([s["token"] for s in steps])})
        result = {
            "model": name,
            "source": source,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "dtype": "float32",
            "end_tokens": ends,
            "prompts": prompts,
        }
        with open(os.path.join(HERE, f"decoder-{name}.json"), "w") as f:
            json.dump(result, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print(name, [p["greedy_text"][:60] for p in prompts], flush=True)
        del model


if __name__ == "__main__":
    main()
