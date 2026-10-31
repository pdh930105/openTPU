"""SmolVLA's card plan: the Spec's mapping onto a design (Spec.check) and the placement
of the fused checkpoint's tensors (Spec's Placement, tools/smolvla_plan.py).

No cached checkpoint needed: a handmade SmolVLA policy over a handmade VLM (a lerobot
config's keys around tiny text/vision configs, both safetensors crafted by hand), the way
the reference's tiny (tests/test_smolvla.py) keeps every shape rule but the counts.
"""
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from opentpu.isasim import Config
from opentpu.llm import load_spec, model_dir
from opentpu.llm.smolvla import (Placement, Spec, VisionSpec, canonical, from_hf_shape,
                                 read_safetensors_headers, stage_of)

TINY_POLICY = {
    "type": "smolvla", "expert_width_multiplier": 0.75, "num_vlm_layers": 2,
    "num_expert_layers": 2, "chunk_size": 6, "num_steps": 3, "max_state_dim": 8,
    "max_action_dim": 4, "tokenizer_max_length": 5, "min_period": 0.004, "max_period": 4.0,
    "attention_mode": "cross_attn", "self_attn_every_n_layers": 2,
    "resize_imgs_with_padding": [512, 512], "vlm_model_name": "fake/fake-vlm",
}
TINY_VLM = {
    "text_config": {"hidden_size": 96, "intermediate_size": 256, "num_attention_heads": 3,
                    "num_key_value_heads": 1, "head_dim": 16, "rms_norm_eps": 1e-5},
    "vision_config": {"hidden_size": 64, "num_attention_heads": 4, "num_hidden_layers": 1,
                      "intermediate_size": 128, "patch_size": 2, "image_size": 8},
    "scale_factor": 4, "model_type": "smolvlm",
}
# the fused checkpoint's tensors: the VLM's (one text linear + bias, the tower's patch
# conv, one head), the policy's overlays over one of them, its expert and its wrapper's
HUB_TENSORS = [
    ("model.text_model.layers.0.mlp.gate_proj.weight", (96, 96), "F32"),
    ("model.text_model.layers.0.mlp.gate_proj.bias", (96,), "F32"),
    ("model.text_model.layers.1.mlp.gate_proj.weight", (96, 96), "F32"),
    ("model.text_model.layers.2.mlp.gate_proj.weight", (96, 96), "F32"),  # beyond the cap
    ("model.vision_model.embeddings.patch_embedding.weight", (64, 3, 2, 2), "BF16"),
    ("lm_head.weight", (96, 96), "BF16"),
]
POLICY_TENSORS = [
    ("model.vlm_with_expert.vlm.model.text_model.layers.0.mlp.gate_proj.weight",
     (96, 96), "BF16"),                              # the policy's copy over the hub's
    ("model.vlm_with_expert.lm_expert.layers.0.self_attn.q_proj.weight", (72, 96), "BF16"),
    ("model.state_proj.weight", (96, 8), "F32"),
    ("normalize_inputs.buffer_observation_state", (8,), "F32"),
]
SNAP = "snapshots/0"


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
def checkpoint(tmp_path, monkeypatch):
    """A fake hub home: the policy's and the VLM's snapshots, their configs and weights."""
    for kind, name, tensors in (("policy", "fake/fake-policy", POLICY_TENSORS),
                                ("vlm", "fake/fake-vlm", HUB_TENSORS)):
        snap = tmp_path / "hub" / ("models--fake--fake-" + kind) / "snapshots" / "0"
        snap.mkdir(parents=True)
        cfg = dict(TINY_POLICY, repo_id=name) if kind == "policy" else dict(TINY_VLM)
        (snap / "config.json").write_text(json.dumps(cfg))
        craft_safetensors(snap / "model.safetensors", tensors)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    return tmp_path / "hub" / "models--fake--fake-policy" / SNAP


def test_load_spec_reaches_the_policy_and_its_vlm(checkpoint):
    s = load_spec(checkpoint)
    assert isinstance(s, Spec)
    assert (s.hidden, s.heads, s.kv_heads, s.head) == (96, 3, 1, 16)
    assert (s.expert_hidden, s.layers, s.expert_layers, s.chunk) == (72, 2, 2, 6)
    assert (s.steps, s.state_dim, s.action_dim, s.lang_len) == (3, 8, 4, 5)
    # the expert's intermediate lerobot's rounding gives for its width
    assert s.expert_intermediate == 256
    assert s.multiple_of == 1


def test_model_dir_resolves_an_hf_id(checkpoint):
    fake_vlm = checkpoint.parent.parent.parent / "models--fake--fake-vlm" / SNAP
    assert model_dir("hf:fake/fake-vlm") == fake_vlm


def test_canonical_names_and_stages():
    assert canonical("model.text_model.layers.0.self_attn.v_proj.weight", "hub") == \
        "vlm.model.text_model.layers.0.self_attn.v_proj.weight"
    assert canonical("lm_head.weight", "hub") == "vlm.lm_head.weight"
    assert stage_of("vlm.lm_head.weight") == "text"
    assert stage_of("vlm.model.vision_model.embeddings.patch_embedding.weight") == "tower"
    assert stage_of("vlm.model.connector.modality_projection.proj.weight") == "connector"
    assert stage_of("vlm_with_expert.lm_expert.norm.weight") == "expert"
    assert stage_of("state_proj.weight") == "heads"
    assert stage_of("normalize_inputs.buffer_observation_state.mean") == "heads"


def test_the_fused_inventory_matches_the_headers(checkpoint):
    """Placement's inventory is the fused checkpoints': every tensor once (the policy's
    overlay staying over the hub's, the hub's layers beyond `num_vlm_layers` dropped) and
    the native bytes equal to the kept headers' spans."""
    pl = Placement.from_checkpoint(checkpoint, cfg=Config(S=1, D=128, ACT_BLOCKS=128))
    vlm = checkpoint.parent.parent.parent / "models--fake--fake-vlm" / SNAP
    used = json.loads((checkpoint / "config.json").read_text())["num_vlm_layers"]
    mine = {}
    for headers, src in ((read_safetensors_headers(vlm / "model.safetensors"), "hub"),
                         (read_safetensors_headers(checkpoint / "model.safetensors"), "policy")):
        for name, (_shape, _dtype, nbytes) in headers.items():
            cn = canonical(name, src)
            if src == "hub" and ".text_model.layers." in cn and \
                    int(cn.split(".")[4]) >= used:      # the truncation the plan applies
                continue
            mine[cn] = nbytes
    # the gate_proj: both checkpoints have it, the plan holds one tensor for it
    gate = "vlm.model.text_model.layers.0.mlp.gate_proj.weight"
    assert sum(1 for t in pl.tensors if t.name == gate) == 1
    assert len(pl.tensors) == len(mine)
    assert sum(t.native_bytes() for t in pl.tensors) == sum(mine.values())
    by = {t.name: t for t in pl.tensors}
    assert set(by) == set(mine)
    # the shapes are the tensors', verbatim but for the conv read as its window matrix
    assert by["vlm.model.vision_model.embeddings.patch_embedding.weight"].shape == (64, 3 * 2 * 2)
    assert by["state_proj.weight"].stage == "heads"
    assert by["vlm_with_expert.lm_expert.layers.0.self_attn.q_proj.weight"].stage == "expert"
    # the conv's bf16 and the wrapper's fp32 stay their checkpoint's native dtype
    assert by["vlm.model.vision_model.embeddings.patch_embedding.weight"].native == "BF16"
    assert by["state_proj.weight"].native == "F32"


def test_chunk_padding_and_pieces(checkpoint):
    """The plan pads a K width that does not divide the design's chunk and cuts a tensor
    over the slot bytes into whole-row pieces that cover it."""
    chunk = Config(S=1, D=128, ACT_BLOCKS=128).S * 128
    pl = Placement.from_checkpoint(checkpoint, cfg=Config(S=1, D=128, ACT_BLOCKS=128))
    by = {t.name: t for t in pl.tensors}
    qp = by["vlm_with_expert.lm_expert.layers.0.self_attn.q_proj.weight"]
    assert (qp.shape, qp.k) == ((72, 96), 128)     # 96 -> 128: the row's tail zero-filled
    sp = by["state_proj.weight"]
    assert (sp.rows, sp.k) == (96, 128)            # (96, 8): K 8 -> 128
    plain = by["vlm.model.text_model.layers.0.mlp.gate_proj.bias"]
    assert (plain.kpad, plain.k, plain.rows) == (0, 96, 1)   # the vectors stay verbatim
    assert chunk == 128                            # (the pad's block, S * D)

    counts = {name: (n, rows) for name, n, rows in pl.pieces(4096)}
    gate = by["vlm.model.text_model.layers.0.mlp.gate_proj.weight"]
    n, rows = counts[gate.name]
    assert rows == 16 and n == 6                   # 16 rows of 32 padded bytes: 4096 == slot
    assert n * rows >= gate.rows
    assert rows * (gate.k * 2) <= 4096             # bf16: 2 bytes an element


def test_the_plan_truncates_the_vlm_to_num_vlm_layers(checkpoint):
    """lerobot truncates the VLM's text stack to the policy's `num_vlm_layers` (the bicmol
    checkpoint: its copies are layers 0..15 of the hub VLM's 32): the plan keeps the used
    layers only -- the fused total is the policy's own weight, the hub's leftovers
    (here layer 2 > num_vlm_layers 2) dropped."""
    pl = Placement.from_checkpoint(checkpoint, cfg=Config(S=1, D=128, ACT_BLOCKS=128))
    assert pl.stages == ("tower", "text", "expert", "heads")   # the fixture's, no connector
    names = {t.name for t in pl.tensors}
    # the cap's layers keep a weight: the policy's overlay at 0, the hub's copy at 1
    assert "vlm.model.text_model.layers.0.mlp.gate_proj.weight" in names
    assert "vlm.model.text_model.layers.1.mlp.gate_proj.weight" in names
    # the hub's layer 2 beyond num_vlm_layers 2 is nobody's: dropped, not placed
    assert not any(n.startswith("vlm.model.text_model.layers.2") for n in names)
    # 3 hub (the overlaid, the layer-1 copy, the conv, the lm_head minus the drop = 5)
    # ... the used set is 8 tensors: 5 hub-side + the policy's 3 non-overlaid
    assert len(pl.tensors) == 8


def test_from_hf_shape_reads_the_conv_as_its_window_matrix():
    assert from_hf_shape((768, 3, 16, 16)) == (768, 768)
    assert from_hf_shape((960, 128)) == (960, 128)
    assert from_hf_shape((768,)) == (768,)


def test_check_the_design_and_the_spec(checkpoint):
    """Spec.check: the query group and the ACT RAM's depth, what the paddings cannot heal;
    everything padded (a 96/72's like SmolVLA's own 960/720) passes."""
    s = load_spec(checkpoint)
    vision = VisionSpec.from_hf(checkpoint)
    ok = Config(S=1, D=128, MCOLS=4, ACT_BLOCKS=128)          # the connector's K 64 * 4**2
    s.check(ok, vision)
    tight = Config(S=1, D=128, MCOLS=4, ACT_BLOCKS=7)         # 896 < 1024
    with pytest.raises(ValueError, match="ACT RAM.*7 blocks"):
        s.check(tight, vision)
    narrow = Config(S=1, D=128, MCOLS=1, ACT_BLOCKS=128)
    with pytest.raises(ValueError, match="query group 3 > MXU columns 1"):
        s.check(narrow, vision)


def test_placement_fits_and_reports(checkpoint):
    """The placed bytes against the design's DRAM (bf16 under 4 GiB, the ints along)."""
    board = Config(S=1, D=128, MCOLS=4, ACT_ROWS=16, TMEM_WORDS=65536, DRAM_BYTES=1 << 32)
    fp32 = bf16 = None
    for fmt in ("bf16", "int8", "fp4", "fp32"):
        pl = Placement.from_checkpoint(checkpoint, wformat=fmt, cfg=board)
        assert pl.fits()
        assert pl.placed_bytes() < pl.cfg.DRAM_BYTES
        if fmt == "fp32":
            fp32 = pl.placed_bytes()
        if fmt == "bf16":
            bf16 = pl.placed_bytes()
    assert fp32 > bf16                             # the formats' bytes along their bits
