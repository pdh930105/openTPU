"""SmolVLA's card image (Spec.image / Image): the fused checkpoint's tensors at byte
addresses in the run's format, the truncation, the K padding, the build's round trip and
the kernels' descriptors. No cached checkpoint needed: the tiny handmade policy over a
handmade VLM (tests/test_smolvla.py's shapes, test_smolvla_plan.py's fixtures)."""
import json
import struct

import numpy as np
import pytest

from opentpu import fp32 as F
from opentpu import quant as Q
from opentpu.isasim import Config
from opentpu.llm import smolvla
from opentpu.llm.smolvla import Image, Spec, VisionSpec, load_weights, stage_of

TINY = dict(hidden=96, heads=6, kv_heads=2, head=16, intermediate=256, chunk=6, steps=8,
            state_dim=8, action_dim=4, lang_len=5, min_period=0.004, max_period=4.0,
            attention_bias=False, mlp_bias=False, attention_mode="cross_attn",
            self_attn_every_n=2, eps=1e-5)
TINY.update(expert_hidden=int(TINY["hidden"] * 0.75))
n2 = int(2 * TINY["expert_hidden"] / 3)
TINY["expert_intermediate"] = 256 * ((int(4 * n2) + 255) // 256)
TINY["layers"] = TINY["expert_layers"] = 4
VTINY = dict(hidden=64, heads=4, head=16, layers=1, intermediate=128, channels=3,
             patch=2, image_size=8, act="gelu_pytorch_tanh", ln_eps=1e-6, scale=2)
VOCAB = 41
CFG = Config(S=1, D=128, MCOLS=4, ACT_BLOCKS=128, DRAM_BYTES=1 << 32)


def tiny_weights():
    """The tiny model's fused weights (the reference's names, test_smolvla.py's rules): the
    text and expert stacks, the tower, the connector, the heads -- plus one hub text layer
    beyond `num_vlm_layers`, the image's truncation to drop."""
    rng = np.random.default_rng(7)
    s = smolvla.Spec(**TINY)
    w = {}

    def stack(kind, layers, hid, inter):
        for i in range(layers):
            n = f"{kind}.layers.{i}"
            w[f"{n}.input_layernorm.weight"] = rng.normal(1, 0.02, hid)
            w[f"{n}.self_attn.q_proj.weight"] = rng.normal(0, 0.02, (s.heads * s.head, hid))
            w[f"{n}.self_attn.k_proj.weight"] = rng.normal(0, 0.02, (s.kv_heads * s.head, hid))
            w[f"{n}.self_attn.v_proj.weight"] = rng.normal(0, 0.02, (s.kv_heads * s.head, hid))
            w[f"{n}.self_attn.o_proj.weight"] = rng.normal(0, 0.02, (hid, s.heads * s.head))
            w[f"{n}.post_attention_layernorm.weight"] = rng.normal(1, 0.02, hid)
            w[f"{n}.mlp.gate_proj.weight"] = rng.normal(0, 0.02, (inter, hid))
            w[f"{n}.mlp.up_proj.weight"] = rng.normal(0, 0.02, (inter, hid))
            w[f"{n}.mlp.down_proj.weight"] = rng.normal(0, 0.02, (hid, inter))

    stack("vlm.model.text_model", s.layers, s.hidden, s.intermediate)
    stack("vlm_with_expert.lm_expert", s.expert_layers, s.expert_hidden, s.expert_intermediate)
    for e in range(s.expert_layers):          # the cross layers' k/v (odd e: every_n 2)
        if e % s.self_attn_every_n == 0:
            continue
        kvw = s.kv_heads * s.head
        for n in ("k_proj", "v_proj"):
            w[f"vlm_with_expert.lm_expert.layers.{e}.self_attn.{n}.weight"] = \
                rng.normal(0, 0.02, (kvw, kvw))
    w["vlm.model.text_model.embed_tokens.weight"] = rng.normal(0, 0.02, (VOCAB, s.hidden))
    w["vlm.model.text_model.norm.weight"] = rng.normal(1, 0.02, s.hidden)
    w["vlm_with_expert.lm_expert.norm.weight"] = rng.normal(1, 0.02, s.expert_hidden)
    w["vlm.model.text_model.layers.9.mlp.gate_proj.weight"] = rng.normal(0, 0.02, (256, 96))
    v = smolvla.VisionSpec(**VTINY)
    P = "vlm.model.vision_model."
    w[f"{P}embeddings.patch_embedding.weight"] = rng.normal(0, 0.2, (v.hidden, 3, 2, 2))
    w[f"{P}embeddings.patch_embedding.bias"] = rng.normal(0, 0.05, v.hidden)
    w[f"{P}embeddings.position_embedding.weight"] = \
        rng.normal(0, 0.05, ((v.image_size // v.patch) ** 2, v.hidden))
    for i in range(v.layers):
        n = f"{P}encoder.layers.{i}"
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            w[f"{n}.self_attn.{proj}.weight"] = rng.normal(0, 0.1, (v.hidden, v.hidden))
            w[f"{n}.self_attn.{proj}.bias"] = rng.normal(0, 0.05, v.hidden)
        w[f"{n}.layer_norm1.weight"] = rng.normal(1, 0.02, v.hidden)
        w[f"{n}.layer_norm1.bias"] = rng.normal(0, 0.02, v.hidden)
        w[f"{n}.layer_norm2.weight"] = rng.normal(1, 0.02, v.hidden)
        w[f"{n}.layer_norm2.bias"] = rng.normal(0, 0.02, v.hidden)
        w[f"{n}.mlp.fc1.weight"] = rng.normal(0, 0.1, (v.intermediate, v.hidden))
        w[f"{n}.mlp.fc1.bias"] = rng.normal(0, 0.05, v.intermediate)
        w[f"{n}.mlp.fc2.weight"] = rng.normal(0, 0.1, (v.hidden, v.intermediate))
        w[f"{n}.mlp.fc2.bias"] = rng.normal(0, 0.05, v.hidden)
    w[f"{P}post_layernorm.weight"] = rng.normal(1, 0.02, v.hidden)
    w[f"{P}post_layernorm.bias"] = rng.normal(0, 0.02, v.hidden)
    w["vlm.model.connector.modality_projection.proj.weight"] = \
        rng.normal(0, 0.02, (s.hidden, v.hidden * v.scale ** 2))
    w["state_proj.weight"] = rng.normal(0, 0.02, (s.hidden, s.state_dim))
    w["state_proj.bias"] = rng.normal(0, 0.02, s.hidden)
    w["action_in_proj.weight"] = rng.normal(0, 0.02, (s.expert_hidden, s.action_dim))
    w["action_in_proj.bias"] = rng.normal(0, 0.02, s.expert_hidden)
    w["action_out_proj.weight"] = rng.normal(0, 0.02, (s.action_dim, s.expert_hidden))
    w["action_out_proj.bias"] = rng.normal(0, 0.02, s.action_dim)
    w["action_time_mlp_in.weight"] = rng.normal(0, 0.02, (s.expert_hidden, 2 * s.expert_hidden))
    w["action_time_mlp_in.bias"] = rng.normal(0, 0.02, s.expert_hidden)
    w["action_time_mlp_out.weight"] = rng.normal(0, 0.02, (s.expert_hidden, s.expert_hidden))
    w["action_time_mlp_out.bias"] = rng.normal(0, 0.02, s.expert_hidden)
    return smolvla.Spec(**TINY), v, w


@pytest.fixture
def img():
    spec, v, w = tiny_weights()
    return Image(spec, CFG, w, cap=64, vision=v, rows=32, npatch=16), spec, v, w


def test_the_image_places_the_fused_inventory(img):
    im, spec, v, w = img
    # the stages in the Placement's order; the hub's layer 9 beyond num_vlm_layers dropped
    firsts = {}
    for name, shape, st, kpad, sizes, addrs in im.tensors:
        assert name in w and name != "vlm.model.text_model.layers.9.mlp.gate_proj.weight"
        if kpad:
            assert addrs[1] - addrs[0] == sizes[0] and addrs[0] >= 0
        else:
            assert addrs[1] == 0 and addrs[0] >= 0
        firsts.setdefault(st, addrs[0])
    assert list(firsts) == ["tower", "connector", "text", "expert", "heads"]
    assert [firsts[s] for s in ("tower", "text", "expert")] == \
        sorted(firsts[s] for s in ("tower", "text", "expert"))
    assert im.nbytes <= CFG.DRAM_BYTES and im.nbytes > im.weights_end > 0
    # the K padding: the text's and expert's 96/72-wide MMs to the chunk, the vectors not
    by = {t[0]: t for t in im.tensors}
    assert by["vlm.model.text_model.layers.0.self_attn.q_proj.weight"][3] == 128   # 96 -> 128
    assert by["vlm_with_expert.lm_expert.layers.0.self_attn.q_proj.weight"][3] == 128
    assert by["vlm_with_expert.lm_expert.layers.1.self_attn.k_proj.weight"][3] == 128  # 32
    assert by["action_time_mlp_in.weight"][3] == 256           # 144 -> 256 (a whole chunk over)
    assert by["state_proj.bias"][3] == 0 and by["state_proj.bias"][4] == (4 * 96, 0)
    # the patch conv read as its window matrix (from_hf_shape): [64, 3, 2, 2] -> [64, 12]
    assert by["vlm.model.vision_model.embeddings.patch_embedding.weight"][1] == (64, 12)
    assert by["vlm.model.vision_model.embeddings.patch_embedding.weight"][3] == 128


def test_the_build_round_trips(img):
    im, spec, v, w = img
    img_bytes = im.build()
    assert len(img_bytes) == im.nbytes
    # a matrix's bytes are the quantizer's over its padded rows, at the tensor's addresses
    name = "vlm_with_expert.lm_expert.layers.0.self_attn.q_proj.weight"
    shape = w[name].shape
    m = np.zeros((shape[0], 128), np.float32)
    m[:, :shape[1]] = w[name]
    q, sc = Q.quantize_mxu(m, "int8", CFG.D)
    da, sa = im.at[name]
    assert np.array_equal(img_bytes[da:da + q.nbytes].reshape(q.shape), q)
    assert np.array_equal(img_bytes[sa:sa + sc.nbytes].reshape(sc.shape), sc)
    # an fp32 vector verbatim, ftz'd
    da = im.at["state_proj.bias"][0]
    assert np.array_equal(img_bytes[da:da + 4 * 96].view(np.float32), F.ftz(w["state_proj.bias"]))


def test_descriptors_and_the_expert_cross_layers(img):
    im, spec, v, w = img
    d = im.descriptors()
    tl = d.text_layer(0)
    assert tl.wq.shape == (spec.heads * spec.head, 128) and tl.kv is im.kv[0]
    assert tl.kv.cap == 64 and tl.kv.d == im.dp
    for e in range(spec.expert_layers):
        el = d.expert_layer(e)
        assert el.norm.shape == (spec.expert_hidden,)
        if e % spec.self_attn_every_n:
            assert len(el.cross_kv) == 2 and el.cross_kv[0].shape == (32, 128)
        else:
            assert not hasattr(el, "cross_kv")
    # the I/O areas as Tensors (the rows are the projections' K: padded to D blocks)
    assert d.io["prefix"].shape == (32, im.hp) and im.hp == 128
    assert d.io["chunk"].shape == (spec.chunk, im.he) and im.he == 128
    assert d.io["x_t"].shape == (spec.chunk, im.ha) and im.ha == 128
    assert d.io["srope"].shape == (spec.chunk, spec.head)
    assert d.io["act"].shape == (spec.chunk, spec.action_dim)


def test_spec_image_and_the_formats(img):
    im, spec, v, w = img
    same = spec.image(CFG, w, cap=64, vision=v, rows=32, npatch=16)
    assert same.nbytes == im.nbytes
    assert same.at == im.at
    with pytest.raises(ValueError, match="unsupported weight format"):
        Image(spec, CFG, w, wformat="bf16")
    fp4 = Image(spec, CFG, w, cap=64, wformat="fp4", vision=v, rows=32, npatch=16)
    assert fp4.weight_bytes() < im.weight_bytes()      # the 4-bit rows are half the int8 ones
    assert fp4.build().shape == (fp4.nbytes,)
    with pytest.raises(ValueError, match="one slice"):
        Image(spec, Config(S=2, D=128, MCOLS=4, ACT_BLOCKS=128, DRAM_BYTES=1 << 32), w)


# ---- load_weights: the fused dict equals Reference.from_hf's ------------------------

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
HUB_TENSORS = [
    ("model.text_model.layers.0.mlp.gate_proj.weight", (96, 96), "F32"),
    ("model.vision_model.embeddings.patch_embedding.weight", (64, 3, 2, 2), "BF16"),
]
POLICY_TENSORS = [
    ("model.vlm_with_expert.vlm.model.text_model.layers.0.mlp.gate_proj.weight",
     (96, 96), "BF16"),
    ("model.state_proj.weight", (96, 8), "F32"),
]


def craft_safetensors(path, tensors) -> None:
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


def test_load_weights_equals_the_reference_s(tmp_path, monkeypatch):
    for kind, name, tensors in (("policy", "fake/fake-policy", POLICY_TENSORS),
                                ("vlm", "fake/fake-vlm", HUB_TENSORS)):
        snap = tmp_path / "hub" / ("models--fake--fake-" + kind) / "snapshots" / "0"
        snap.mkdir(parents=True)
        cfg = dict(TINY_POLICY, repo_id=name) if kind == "policy" else dict(TINY_VLM)
        (snap / "config.json").write_text(json.dumps(cfg))
        craft_safetensors(snap / "model.safetensors", tensors)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    policy = tmp_path / "hub" / "models--fake--fake-policy" / "snapshots" / "0"
    lw, rw = load_weights(policy), smolvla.Reference.from_hf(policy).w
    assert set(lw) == set(rw)
    assert all(np.array_equal(lw[k], rw[k]) for k in lw)
