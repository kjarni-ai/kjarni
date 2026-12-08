"""Writes a tiny random Qwen 3.5 with a vision tower, two synthetic images and
what transformers computes with them, for tests.rs: the image processor's
patches, the encoder's and merger's outputs, the logits of a prompt holding
both images, and its greedy continuation.

    python make.py   # in this folder, with torch, transformers 5.16 and pillow
"""
import json

import numpy as np
import torch
from PIL import Image
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

torch.manual_seed(0)
IMAGE, START, END = 250, 251, 252
config = Qwen3_5Config(
    text_config=dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"],
        max_position_embeddings=512,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
        },
        eos_token_id=1,
    ),
    vision_config=dict(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        num_position_embeddings=16,
        out_hidden_size=64,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        deepstack_visual_indexes=[],
    ),
    image_token_id=IMAGE,
    video_token_id=253,
    vision_start_token_id=START,
    vision_end_token_id=END,
    tie_word_embeddings=False,
)
model = Qwen3_5ForConditionalGeneration(config).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("A_log"):
            p.uniform_(-1.0, 1.0)
        elif "visual" in name:
            p.normal_(0.0, 0.2)
        else:
            p.normal_(0.0, 0.3)
model.save_pretrained(".", safe_serialization=True)

processor = Qwen2VLImageProcessorPil(
    min_pixels=32 * 32, max_pixels=1 << 24, patch_size=16, temporal_patch_size=2,
    merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3,
)
with open("preprocessor_config.json", "w") as f:
    json.dump({
        "size": {"shortest_edge": 32 * 32, "longest_edge": 1 << 24},
        "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5] * 3, "image_std": [0.5] * 3,
    }, f, indent=2)


def synthetic(width, height, seed):
    """The same bytes tests.rs makes: a pattern any resize would blur."""
    y, x, c = np.meshgrid(np.arange(height), np.arange(width), np.arange(3), indexing="ij")
    return ((x * 7 + y * 13 + c * 50 + seed * 31 + (x * y) % 17) % 256).astype(np.uint8)


# 112x80 rounds to 128x64 and 40x48 to 32x64: both round half to even.
sizes = [(112, 80, 1), (40, 48, 2)]
images = [synthetic(w, h, s) for w, h, s in sizes]
batch = processor([Image.fromarray(i) for i in images], return_tensors="pt")
pixel_values, grids = batch["pixel_values"].float(), batch["image_grid_thw"]
tokens = [int(g.prod()) // 4 for g in grids]

ids = [5, 17, START] + [IMAGE] * tokens[0] + [END, 99, 3, START] + [IMAGE] * tokens[1] + [END, 42, 7]
input_ids = torch.tensor([ids])
types = (input_ids == IMAGE).int()

with torch.no_grad():
    visual = model.model.visual(pixel_values, grid_thw=grids, return_dict=True)
    out = model(input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=grids,
                mm_token_type_ids=types)
    generated = model.generate(input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=grids,
                               mm_token_type_ids=types, max_new_tokens=10, do_sample=False,
                               eos_token_id=None)
    positions, delta = model.model.get_rope_index(input_ids, types, image_grid_thw=grids)

first = int(grids[0].prod())
expected = {
    "sizes": [[w, h, s] for w, h, s in sizes],
    "grids": grids.tolist(),
    "pixel_values": [pixel_values[:first].tolist(), pixel_values[first:].tolist()],
    "encoded_first": visual.last_hidden_state[:first].tolist(),
    "merged": visual.pooler_output.tolist(),
    "ids": ids,
    "positions": positions[:, 0].T.tolist(),
    "delta": int(delta[0, 0]),
    "logits": out.logits[0].tolist(),
    "greedy": generated[0, len(ids):].tolist(),
}


def rounded(v):
    """Six decimals, well inside the tests' tolerances, a third the size."""
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, list):
        return [rounded(x) for x in v]
    return v


with open("expected.json", "w") as f:
    json.dump({k: rounded(v) for k, v in expected.items()}, f)
print("tokens per image", tokens, "grids", grids.tolist(), "delta", int(delta[0, 0]))
