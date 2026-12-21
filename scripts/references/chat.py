"""Reference for crates/kjarni/tests/chat_from_folder.rs: the prompt
apply_chat_template renders, its ids, and 24 greedy tokens from
AutoModelForCausalLM in float32 on the CPU.

usage: python chat.py WORK_DIR   (writes tests/golden/chat.json)
"""
import os
import sys
import warnings

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from _common import assemble, snapshot, write

warnings.filterwarnings("ignore")

CONVOS = [
    [{"role": "user", "content": "What is the capital of Iceland? Answer in one sentence."}],
    [{"role": "system", "content": "You are a terse assistant."},
     {"role": "user", "content": "Name three colours."}],
    [{"role": "user", "content": "Hi!"},
     {"role": "assistant", "content": "Hello! How can I help?"},
     {"role": "user", "content": "Count from 1 to 5."}],
]

FILES = ["*.json", "*.safetensors", "*.model", "*.jinja", "*.txt"]
SPM = ["*.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"]


def folders(out):
    """Four folders: two with a tokenizer.json, and two SentencePiece models
    without one, so their tokenizer is built from tokenizer.model."""
    d = {}
    d["qwen05"] = assemble(os.path.join(out, "qwen05"),
                           [snapshot("Qwen/Qwen2.5-0.5B-Instruct", FILES)], skip=())
    d["llama32-1b"] = assemble(os.path.join(out, "llama32-1b"), [
        snapshot("unsloth/Llama-3.2-1B-Instruct", FILES),
        snapshot("unsloth/Llama-3.2-1B-Instruct", ["*.json"])], skip=())
    d["tinyllama-spm"] = assemble(os.path.join(out, "tinyllama-spm"), [
        snapshot("TinyLlama/TinyLlama-1.1B-Chat-v1.0", FILES)])
    d["phi35-spm"] = assemble(os.path.join(out, "phi35-spm"), [
        snapshot("microsoft/Phi-3.5-mini-instruct", FILES),
        snapshot("microsoft/Phi-3.5-mini-instruct", SPM)])
    return d


def main(out):
    out = os.path.abspath(os.path.join(out, "chat"))
    result = {"transformers": transformers.__version__, "models": {}}
    for name, d in folders(out).items():
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float32).eval()
        cases = []
        for msgs in CONVOS:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            with torch.no_grad():
                gen = model.generate(torch.tensor([ids]),
                                     attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                                     do_sample=False, max_new_tokens=24)
            new = gen[0, len(ids):].tolist()
            cases.append({"messages": msgs, "prompt": prompt, "prompt_ids": ids, "new_ids": new,
                          "text": tok.decode(new, skip_special_tokens=True)})
            print(name, repr(cases[-1]["text"][:80]), file=sys.stderr)
        result["models"][name] = {"dir": d, "class": type(tok).__name__, "cases": cases}
        del model
    write("chat", result)


if __name__ == "__main__":
    main(sys.argv[1])
