"""Writes gguf/tiny.gguf and gguf/tiny_q8.gguf: the checkpoint make.py writes,
laid out as llama.cpp's convert_hf_to_gguf.py lays out Phi-3 (its Phi3MiniModel
class), for tests.rs. They get their own folder: `kjarni inspect` on a folder
holding a GGUF reads the GGUF, and the CLI tests inspect this one for its
config.json. Loading a GGUF reads tokenizer.json from beside it, so a copy goes
there too.

What the converter does, and this repeats:
- qkv_proj and gate_up_proj stay fused, as attn_qkv and ffn_up;
- LongRoPE's factor lists become the tensors rope_factors_short.weight and
  rope_factors_long.weight, and its attention factor sqrt(1 + ln(s) / ln(n))
  a key, for s the stretch and n the trained context;
- the token ids come from config.json.

tiny.gguf keeps every weight in F32. tiny_q8.gguf stores every 2-D weight but
the embedding table as Q8_0, so the fused projections are split by row range
in quantized blocks.

    pip install gguf   # llama.cpp's gguf-py
    python make_gguf.py
"""
import json
import os
import shutil
import math
import struct

import numpy as np
import gguf

with open("config.json") as f:
    cfg = json.load(f)


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        assert info["dtype"] == "F32", name
        a, b = info["data_offsets"]
        out[name] = np.frombuffer(data[a:b], dtype=np.float32).reshape(info["shape"]).copy()
    return out


names = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.qkv_proj.weight": "attn_qkv.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "mlp.gate_up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}

hf = read_safetensors("model.safetensors")
tensors = {}
for name, t in hf.items():
    if name == "model.embed_tokens.weight":
        tensors["token_embd.weight"] = t
    elif name == "model.norm.weight":
        tensors["output_norm.weight"] = t
    elif name == "lm_head.weight":
        tensors["output.weight"] = t
    else:
        _, _, layer, suffix = name.split(".", 3)
        tensors[f"blk.{layer}.{names[suffix]}"] = t
scaling = cfg["rope_scaling"]
tensors["rope_factors_short.weight"] = np.array(scaling["short_factor"], dtype=np.float32)
tensors["rope_factors_long.weight"] = np.array(scaling["long_factor"], dtype=np.float32)

head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
trained = cfg["original_max_position_embeddings"]
stretch = cfg["max_position_embeddings"] / trained


os.makedirs("gguf", exist_ok=True)
shutil.copy("tokenizer.json", "gguf/tokenizer.json")


def write(path, quantized):
    w = gguf.GGUFWriter(path, "phi3")
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_uint32("phi3.rope.scaling.original_context_length", trained)
    w.add_embedding_length(cfg["hidden_size"])
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_head_count_kv(cfg["num_key_value_heads"])
    w.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    w.add_rope_dimension_count(head_dim)
    w.add_rope_freq_base(cfg["rope_theta"])
    w.add_float32("phi3.rope.scaling.attn_factor", math.sqrt(1 + math.log(stretch) / math.log(trained)))
    w.add_bos_token_id(cfg["bos_token_id"])
    w.add_eos_token_id(cfg["eos_token_id"])
    w.add_pad_token_id(cfg["pad_token_id"])
    for name in sorted(tensors):
        t = np.ascontiguousarray(tensors[name], dtype=np.float32)
        if quantized and t.ndim == 2 and name != "token_embd.weight":
            q = gguf.quants.quantize(t, gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(name, t)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {path}: {len(tensors)} tensors")


write("gguf/tiny.gguf", quantized=False)
write("gguf/tiny_q8.gguf", quantized=True)
