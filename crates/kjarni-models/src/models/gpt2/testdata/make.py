"""Writes a tiny random GPT-2 and what transformers computes with it, for
tests.rs: learned positions, LayerNorm, Conv1D weights and a tied LM head, with
three heads.

    python make.py   # in this folder, with torch, transformers 4.57 and tokenizers
"""
import json

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel

torch.manual_seed(0)
config = GPT2Config(
    vocab_size=256,
    n_embd=48,
    n_layer=2,
    n_head=3,
    n_positions=512,
    bos_token_id=1,
    eos_token_id=2,
)
model = GPT2LMHeadModel(config).eval()
with torch.no_grad():
    for p in model.parameters():
        p.normal_(0.0, 0.3)
model.save_pretrained(".", safe_serialization=True)

vocab = {f"t{i}": i for i in range(config.vocab_size)}
tok = Tokenizer(models.WordLevel(vocab, unk_token="t0"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok.save("tokenizer.json")


def logits(ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids])).logits[0]


def greedy(ids, n):
    # The argmax of a full forward pass, one token at a time. On the tiny Llama's
    # long prompt, transformers 4.57's generate() takes a different token at a
    # near-tie than both this and a step-by-step loop over its KV cache.
    ids = list(ids)
    out = []
    for _ in range(n):
        out.append(int(logits(ids)[-1].argmax()))
        ids.append(out[-1])
    return out


short = [5, 17, 99, 3, 42, 200, 7, 8]
long = [(i * 37 + 11) % config.vocab_size for i in range(90)]
expected = {
    "short_ids": short,
    "short_logits": logits(short).tolist(),
    "short_greedy": greedy(short, 12),
    "long_ids": long,
    "long_last_logits": logits(long)[-1].tolist(),
    "long_greedy": greedy(long, 12),
    # What `kjarni generate` does with the short prompt as text: it starts with
    # the start-of-text token from the config.
    "bos_short_greedy": greedy([config.bos_token_id] + short, 12),
}
with open("expected.json", "w") as f:
    json.dump(expected, f)
