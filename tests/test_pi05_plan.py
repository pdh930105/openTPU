"""π0.5's card plan: the Spec's mapping onto a design (Spec.check) and the placement of
the checkpoint's tensors (pi05.Placement, tools/pi05_plan.py).

No cached checkpoint needed: a handmade lerobot π0.5 policy directory (its config's keys
around a tiny PaliGemma vision config) and a handcrafted safetensors, the way the
reference's tiny (tests/test_pi05.py) keeps every shape rule but the counts.
"""
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from opentpu.isasim import Config
from opentpu.llm import load_spec
from opentpu.llm.pi05 import (Placement, Spec, VisionSpec, from_hf_shape, stage_of,
                              read_safetensors_headers)

W = "model.paligemma_with_expert."
TINY_POLICY = {
    "type": "pi05", "paligemma_variant": "gemma_300m", "action_expert_variant": "gemma_300m",
    "chunk_size": 6, "n_action_steps": 6, "max_state_dim": 8, "max_action_dim": 4,
    "num_inference_steps": 3, "tokenizer_max_length": 5, "min_period": 0.004,
    "max_period": 4.0, "image_resolution": [28, 28], "empty_cameras": 1,
    "input_features": {"observation.images.image": {"type": "VISUAL", "shape": [3, 28, 28]},
                       "observation.images.image2": {"type": "VISUAL",
                                                     "shape": [3, 28, 28]},
                       "observation.state": {"type": "STATE", "shape": [8]},
                       "observation.images.empty_camera_0": {"type": "VISUAL",
                                                             "shape": [3, 28, 28]}},
    "output_features": {"action": {"type": "ACTION", "shape": [7]}},
}
TINY_VLM = {"vision_config": {"hidden_size": 64, "num_attention_heads": 4,
                              "num_hidden_layers": 1, "intermediate_size": 128,
                              "patch_size": 14, "image_size": 28, "num_channels": 3,
                              "hidden_act": "gelu_pytorch_tanh", "layer_norm_eps": 1e-6},
            "text_config": {"hidden_size": 1024}}
TENSORS = [
    # the tied embedding (the only table the checkpoint holds) and PaliGemma's stack
    (W + "paligemma.lm_head.weight", (8192, 2048), "BF16"),
    (W + "paligemma.model.language_model.layers.0.self_attn.q_proj.weight",
     (2048, 2048), "BF16"),
    (W + "paligemma.model.language_model.layers.0.mlp.down_proj.weight",
     (2048, 16384), "BF16"),
    (W + "paligemma.model.language_model.norm.weight", (2048,), "F32"),
    (W + "paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight",
     (64, 3, 14, 14), "BF16"),
    (W + "paligemma.model.vision_tower.vision_model.encoder.layers.0.mlp.fc2.weight",
     (64, 128), "BF16"),
    (W + "paligemma.model.multi_modal_projector.linear.weight", (2048, 64), "BF16"),
    (W + "paligemma.model.multi_modal_projector.linear.bias", (2048,), "BF16"),
    # the expert: PiGemma's gainless adaRMS `dense`, its stack, and the unused lm_head
    (W + "gemma_expert.model.layers.0.input_layernorm.dense.weight", (3072, 1024), "F32"),
    (W + "gemma_expert.model.norm.dense.bias", (3072,), "F32"),
    (W + "gemma_expert.lm_head.weight", (8192, 1024), "BF16"),
    # the wrapper's heads
    ("model.action_in_proj.weight", (1024, 32), "F32"),
    ("model.action_out_proj.weight", (32, 1024), "F32"),
    ("model.time_mlp_in.weight", (1024, 1024), "F32"),
    ("normalize_inputs.buffer_observation_state", (8,), "F32"),
]


def craft_safetensors(path: Path, tensors) -> None:
    """A safetensors file as the reader expects: 8-byte LE header length, the JSON header
    (contiguous data_offsets), then the tensors' bytes (zeros)."""
    header, blob = {}, bytearray()
    elems = {"F32": 4, "BF16": 2}
    for name, shape, dtype in tensors:
        n = int(np.prod(shape)) * elems[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [len(blob), len(blob) + n]}
        blob += bytes(n)
    j = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(j)))
        f.write(j)
        f.write(bytes(blob))


@pytest.fixture
def checkpoint(tmp_path):
    snap = tmp_path / "policy"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(TINY_POLICY))
    craft_safetensors(snap / "model.safetensors", TENSORS)
    return snap


@pytest.fixture
def vlm_dir(tmp_path):
    snap = tmp_path / "paligemma"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(TINY_VLM))
    return snap


def test_load_spec_reaches_the_policy(checkpoint):
    s = load_spec(checkpoint)
    assert isinstance(s, Spec)
    assert (s.hidden, s.expert_hidden) == (1024, 1024)     # (both variants: gemma_300m)
    assert (s.heads, s.kv_heads, s.head) == (8, 1, 256)
    assert (s.chunk, s.steps, s.action_dim, s.state_dim) == (6, 3, 4, 8)
    assert (s.lang_len, s.images, s.image_tokens) == (5, 3, 4)   # 28 / 14 = 2 a side
    assert s.prefix_len == 3 * 4 + 5
    assert s.group == 8


def test_the_variants_shapes():
    """`get_gemma_config`: PaliGemma's gemma_2b and the expert's gemma_300m."""
    import opentpu.llm.pi05 as p
    assert p.GEMMA_VARIANTS["gemma_2b"] == (2048, 18, 16384, 8, 1, 256)
    assert p.GEMMA_VARIANTS["gemma_300m"] == (1024, 18, 4096, 8, 1, 256)


def test_stages_by_name():
    assert stage_of("paligemma.model.vision_tower.vision_model.encoder.layers.0.x") == "tower"
    assert stage_of("paligemma.model.multi_modal_projector.linear.weight") == "connector"
    assert stage_of("paligemma.model.language_model.layers.0.x") == "text"
    assert stage_of("paligemma.lm_head.weight") == "text"
    assert stage_of("gemma_expert.model.layers.0.x") == "expert"
    assert stage_of("action_in_proj.weight") == "heads"
    assert stage_of("time_mlp_out.bias") == "heads"


def test_from_hf_shape_reads_the_patch_conv_as_its_window():
    assert from_hf_shape((64, 3, 14, 14)) == (64, 3 * 14 * 14)
    assert from_hf_shape((2048, 16384)) == (2048, 16384)
    assert from_hf_shape((2048,)) == (2048,)


def test_the_inventory_drops_the_experts_lm_head(checkpoint):
    """The expert never reads `gemma_expert.lm_head` (its rows go to `action_out_proj`), so
    the plan drops the 257152 x 1024 table; the wrapper's names lose their `model.`."""
    pl = Placement.from_checkpoint(checkpoint, cfg=Config(S=1, D=128, ACT_BLOCKS=128))
    names = {t.name for t in pl.tensors}
    assert pl.dropped == ("gemma_expert.lm_head.weight",)
    assert "gemma_expert.lm_head.weight" not in names
    assert "action_in_proj.weight" in names and "paligemma.lm_head.weight" in names
    assert pl.stages == ("tower", "connector", "text", "expert", "heads")
    # the native bytes are the file's, minus the dropped table
    headers = read_safetensors_headers(checkpoint / "model.safetensors")
    dropped = headers[W + "gemma_expert.lm_head.weight"][2]
    assert pl.native_bytes() == sum(h[2] for h in headers.values()) - dropped


def test_chunk_padding_and_the_embedding_on_the_host(checkpoint):
    """A K width that does not divide the design's chunk is padded (the action chunk's 32 ->
    128, the patch conv's 588 -> 640); the tied table is reported as what the host may keep."""
    cfg = Config(S=1, D=128, ACT_BLOCKS=128)
    pl = Placement.from_checkpoint(checkpoint, cfg=cfg)
    by = {t.name: t for t in pl.tensors}
    assert (by["action_in_proj.weight"].shape, by["action_in_proj.weight"].k) == ((1024, 32),
                                                                                128)
    conv = by["paligemma.model.vision_tower.vision_model.embeddings."
              "patch_embedding.weight"]
    assert (conv.shape, conv.k) == ((64, 588), 640)
    # a K that divides stays verbatim; a vector keeps its own width
    assert by["paligemma.model.language_model.layers.0.self_attn.q_proj.weight"].kpad == 0
    norm = by["paligemma.model.language_model.norm.weight"]
    assert (norm.kpad, norm.k, norm.rows) == (0, 2048, 1)
    # the tied table: bf16 of 8192 x 2048
    assert pl.host_embed_bytes() == by["paligemma.lm_head.weight"].bytes()
    assert pl.host_embed_bytes() == 8192 * 2048 * 2
    assert pl.placed_bytes() - pl.host_embed_bytes() < pl.placed_bytes()


def test_pieces_cut_a_tensor_over_the_slot(checkpoint):
    cfg = Config(S=1, D=128, ACT_BLOCKS=128)
    pl = Placement.from_checkpoint(checkpoint, cfg=cfg)
    counts = {name: (n, rows) for name, n, rows in pl.pieces(4096)}
    q = "paligemma.model.language_model.layers.0.self_attn.q_proj.weight"
    n, rows = counts[q]
    assert rows * 2048 * 2 <= 4096 and n * rows >= 2048


def test_check_the_design_and_the_spec(vlm_dir):
    """Spec.check: π0.5's 8:1 query group needs 8 MXU columns, and no stage's inner K may
    pass the ACT RAM's depth (PaliGemma's MLP is 16384, the card's ACT RAM exactly)."""
    s = Spec(hidden=2048, expert_hidden=1024, intermediate=16384, expert_intermediate=4096,
             heads=8, kv_heads=1, head=256, layers=18, expert_layers=18, eps=1e-6, chunk=50,
             steps=10, action_dim=32, state_dim=32, lang_len=200, images=3,
             image_tokens=256, min_period=0.004, max_period=4.0)
    vision = VisionSpec.from_hf(vlm_dir)
    s.check(Config(S=1, D=128, MCOLS=8, ACT_BLOCKS=128), vision)   # the 8 GiB plan's design
    with pytest.raises(ValueError, match="query group 8 > MXU columns 4"):
        s.check(Config(S=1, D=128, MCOLS=4, ACT_BLOCKS=128), vision)
    with pytest.raises(ValueError, match="ACT RAM.*127 blocks"):
        s.check(Config(S=1, D=128, MCOLS=8, ACT_BLOCKS=127), vision)


def test_vision_spec_reads_paligemmas_config(vlm_dir):
    v = VisionSpec.from_hf(vlm_dir)
    assert (v.hidden, v.heads, v.head, v.layers) == (64, 4, 16, 1)
    assert (v.patch, v.image_size, v.tokens) == (14, 28, 4)
    assert v.text_hidden == 1024
