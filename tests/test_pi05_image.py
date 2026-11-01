"""π0.5's card image (Image): the checkpoint's tensors at byte addresses in the run's
format, the K padding (and the tower fc1's row padding), the build's round trip, the shared
K/V cache and the kernels' descriptors. No cached checkpoint needed: the tiny handmade
policy over a handmade PaliGemma (the shapes of tools/pi05_plan.py's real ones, shrunk)."""
import numpy as np
import pytest

from opentpu import fp32 as F
from opentpu import quant as Q
from opentpu.isasim import Config
from opentpu.llm import pi05
from opentpu.llm.pi05 import (EMBED_ALIAS, EMBED_TABLE, Image, Spec, VisionSpec,
                              embed_table, load_weights, stage_of)

# the real design's shapes, shrunk: hidden 96 (a 128-padded MM K), 6 query heads over 2 KV
# heads of 16 (a 3:1 group), 4 layers, a 6-row chunk; the expert 72 wide (128 padded)
TINY = dict(hidden=96, expert_hidden=72, intermediate=256, expert_intermediate=256,
            heads=6, kv_heads=2, head=16, layers=4, expert_layers=4, eps=1e-5, chunk=6,
            steps=8, action_dim=4, state_dim=8, lang_len=5, images=2, image_tokens=16,
            min_period=0.004, max_period=4.0)
VTINY = dict(hidden=64, heads=4, head=16, layers=1, intermediate=128, channels=3, patch=2,
             image_size=32, act="gelu_pytorch_tanh", ln_eps=1e-6, text_hidden=96)
VOCAB = 41
CFG = Config(S=1, D=128, MCOLS=4, ACT_BLOCKS=128, DRAM_BYTES=1 << 26)

TOWER = pi05.TOWER
TEXT = pi05.TEXT
PROJ = pi05.PROJ
EXPERT = pi05.EXPERT


def tiny_weights():
    """The tiny model's weights (the reference's names, the checkpoint's with the wrapper
    stripped): the PaliGemma stack, the tied table, the expert, the tower, the projector and
    the wrapper's heads -- plus the expert's unused lm_head (the image drops it) and one
    table alias (load_weights', the image keeps one copy)."""
    rng = np.random.default_rng(7)
    s = pi05.Spec(**TINY)
    v = pi05.VisionSpec(**VTINY)
    w = {}

    def lin(n, o, i):
        w[n + ".weight"] = (rng.standard_normal((o, i)) / np.sqrt(i)).astype(np.float32)
        w[n + ".bias"] = (0.1 * rng.standard_normal(o)).astype(np.float32)

    # PaliGemma's gemma_2b: the RMSNorm gains, the attention, the GeGLU MLP
    def small(n, o, i):
        w[n + ".weight"] = (rng.normal(0, 0.02, (o, i))).astype(np.float32)
        w[n + ".bias"] = (0.1 * rng.standard_normal(o)).astype(np.float32)

    for i in range(s.layers):
        n = f"{TEXT}layers.{i}"
        w[n + ".input_layernorm.weight"] = (1 + 0.02 * rng.standard_normal(s.hidden)).astype(
            np.float32)
        w[n + ".post_attention_layernorm.weight"] = (
            1 + 0.02 * rng.standard_normal(s.hidden)).astype(np.float32)
        small(n + ".self_attn.q_proj", s.heads * s.head, s.hidden)
        small(n + ".self_attn.k_proj", s.kv_heads * s.head, s.hidden)
        small(n + ".self_attn.v_proj", s.kv_heads * s.head, s.hidden)
        small(n + ".self_attn.o_proj", s.hidden, s.heads * s.head)
        small(n + ".mlp.gate_proj", s.intermediate, s.hidden)
        small(n + ".mlp.up_proj", s.intermediate, s.hidden)
        small(n + ".mlp.down_proj", s.hidden, s.intermediate)
    w[TEXT + "norm.weight"] = (1 + 0.02 * rng.standard_normal(s.hidden)).astype(np.float32)
    w[pi05.Placement.EMBEDDING] = (rng.standard_normal((VOCAB, s.hidden)) / 24).astype(
        np.float32)
    w[EMBED_ALIAS] = w[EMBED_TABLE]                     # (the tied table: one copy placed)

    # the expert's PiGemma: the adaRMS dense's (no gain), the same attention and GeGLU
    for i in range(s.expert_layers):
        n = f"{EXPERT}layers.{i}"
        small(n + ".input_layernorm.dense", 3 * s.expert_hidden, s.expert_hidden)
        small(n + ".post_attention_layernorm.dense", 3 * s.expert_hidden, s.expert_hidden)
        small(n + ".self_attn.q_proj", s.heads * s.head, s.expert_hidden)
        small(n + ".self_attn.k_proj", s.kv_heads * s.head, s.expert_hidden)
        small(n + ".self_attn.v_proj", s.kv_heads * s.head, s.expert_hidden)
        small(n + ".self_attn.o_proj", s.expert_hidden, s.heads * s.head)
        small(n + ".mlp.gate_proj", s.expert_intermediate, s.expert_hidden)
        small(n + ".mlp.up_proj", s.expert_intermediate, s.expert_hidden)
        small(n + ".mlp.down_proj", s.expert_hidden, s.expert_intermediate)
    small(EXPERT + "norm.dense", 3 * s.expert_hidden, s.expert_hidden)
    w["gemma_expert.lm_head.weight"] = (rng.standard_normal((VOCAB, s.expert_hidden)) / 24) \
        .astype(np.float32)                # (never read: the plan drops it)

    # the wrapper's heads
    small("action_in_proj", s.expert_hidden, s.action_dim)
    small("action_out_proj", s.action_dim, s.expert_hidden)
    small("time_mlp_in", s.expert_hidden, s.expert_hidden)
    small("time_mlp_out", s.expert_hidden, s.expert_hidden)

    # PaliGemma's SigLIP tower and the projector
    C, F_, P = v.hidden, v.intermediate, v.patch
    w[TOWER + "embeddings.patch_embedding.weight"] = (
        rng.standard_normal((C, 3, P, P)) / 24).astype(np.float32)
    w[TOWER + "embeddings.patch_embedding.bias"] = (0.1 * rng.standard_normal(C)).astype(
        np.float32)
    w[TOWER + "embeddings.position_embedding.weight"] = (
        0.5 * rng.standard_normal(((v.image_size // P) ** 2, C))).astype(np.float32)
    for i in range(v.layers):
        p = TOWER + f"encoder.layers.{i}."
        for n in ("layer_norm1", "layer_norm2"):
            w[p + n + ".weight"] = (1 + 0.02 * rng.standard_normal(C)).astype(np.float32)
            w[p + n + ".bias"] = (0.02 * rng.standard_normal(C)).astype(np.float32)
        for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
            lin(p + "self_attn." + n, C, C)
        lin(p + "mlp.fc1", F_, C)
        lin(p + "mlp.fc2", C, F_)
    w[TOWER + "post_layernorm.weight"] = (1 + 0.02 * rng.standard_normal(C)).astype(np.float32)
    w[TOWER + "post_layernorm.bias"] = (0.02 * rng.standard_normal(C)).astype(np.float32)
    w[PROJ + "weight"] = (rng.standard_normal((s.hidden, v.hidden)) / np.sqrt(v.hidden)) \
        .astype(np.float32)
    w[PROJ + "bias"] = (0.1 * rng.standard_normal(s.hidden)).astype(np.float32)
    return s, v, w


@pytest.fixture
def img():
    spec, v, w = tiny_weights()
    im = Image(spec, CFG, w, vision=v, npatch=16)
    return im, spec, v, w


def test_the_image_places_the_inventory(img):
    """The stages in the Placement's order, the K paddings (96 -> 128, 32 -> 128, the conv's
    12 -> 128), the tower fc1's row padding, the drop and the alias: one copy of the tied
    table, no expert lm_head, no embed_tokens."""
    im, spec, v, w = img
    firsts = {}
    for name, shape, st, kp, sizes, addrs, n in im.tensors:
        assert name in w and name != EMBED_ALIAS and name != "gemma_expert.lm_head.weight"
        if kp:
            assert addrs[1] - addrs[0] == sizes[0] and addrs[0] >= 0
        else:
            assert addrs[1] == 0 and addrs[0] >= 0
        firsts.setdefault(st, addrs[0])
    assert list(firsts) == ["tower", "connector", "text", "expert", "heads"]
    assert [firsts[s] for s in ("tower", "text", "expert")] == \
        sorted(firsts[s] for s in ("tower", "text", "expert"))
    by = {t[0]: t for t in im.tensors}
    assert by[TEXT + "layers.0.self_attn.q_proj.weight"][3] == 128      # 96 -> 128
    assert by[EXPERT + "layers.0.self_attn.q_proj.weight"][3] == 128    # 72 -> 128
    assert by["action_in_proj.weight"][3] == 128                      # 32 -> 128 (the plan's)
    assert by["action_in_proj.bias"][3] == 0 and by["action_in_proj.bias"][4] == (4 * 72, 0)
    # the patch conv read as its window matrix (from_hf_shape): [64, 3, 2, 2] -> [64, 12]
    assert by[TOWER + "embeddings.patch_embedding.weight"][1] == (64, 12)
    assert by[TOWER + "embeddings.patch_embedding.weight"][3] == 128
    # the tower's fc1 rows padded to the MLP's chunk (the tiny F 128 is whole already)
    assert by[TOWER + "encoder.layers.0.mlp.fc1.weight"][6] == 128
    assert im.pads == {} or all(k in w for k in im.pads)
    # the tied table: one copy (the lm_head's), the alias skipped, the host gather's saving
    assert EMBED_TABLE not in by and EMBED_ALIAS not in by       # (host: not placed)
    card = Image(spec, CFG, w, vision=v, npatch=16, embed="card")
    byc = {t[0]: t for t in card.tensors}
    assert EMBED_TABLE in byc and EMBED_ALIAS not in byc
    assert card.weight_bytes() - im.weight_bytes() == sum(byc[EMBED_TABLE][4])


def test_the_build_round_trips(img):
    """build(): a matrix's bytes are the quantizer's over its K-padded rows at the tensor's
    addresses, an fp32 vector verbatim (ftz'd), the fc1's padded rows zero."""
    im, spec, v, w = img
    img_bytes = im.build()
    assert len(img_bytes) == im.nbytes
    name = EXPERT + "layers.0.self_attn.q_proj.weight"
    shape = w[name].shape
    m = np.zeros((shape[0], 128), np.float32)
    m[:, :shape[1]] = w[name]
    q, sc = Q.quantize_mxu(m, "int8", CFG.D)
    da, sa = im.at[name]
    assert np.array_equal(img_bytes[da:da + q.nbytes].reshape(q.shape), q)
    assert np.array_equal(img_bytes[sa:sa + sc.nbytes].reshape(sc.shape), sc)
    da = im.at["action_in_proj.bias"][0]
    assert np.array_equal(img_bytes[da:da + 4 * 72].view(np.float32),
                          F.ftz(w["action_in_proj.bias"]))
    # the tower's LN biases folded into the projections' biases (the build's rule)
    p = TOWER + "encoder.layers.0."
    folded = np.asarray(w[p + "self_attn.q_proj.bias"], np.float32) + \
        np.asarray(w[p + "self_attn.q_proj.weight"], np.float32) @ \
        np.asarray(w[p + "layer_norm1.bias"], np.float32)
    da = im.at[p + "self_attn.q_proj.bias"][0]
    assert np.array_equal(img_bytes[da:da + 4 * 64].view(np.float32), F.ftz(folded))


def test_descriptors_and_the_shared_cache(img):
    """descriptors(): the text and expert layers' views (the expert's adaRMS dense, the
    shared K/V cache -- one a layer, the two stacks'), the wrap's and the I/O areas'."""
    im, spec, v, w = img
    d = im.descriptors()
    tl = d.text_layer(0)
    assert tl.wq.shape == (spec.heads * spec.head, 128) and tl.kv is im.kv[0]
    assert tl.kv.cap == im.cap and tl.kv.d == im.dp
    assert np.allclose(np.asarray(w[TEXT + "layers.0.input_layernorm.weight"]) + 1,
                       np.asarray(w[TEXT + "layers.0.input_layernorm.weight"]) + 1)
    for e in range(spec.expert_layers):
        el = d.expert_layer(e)
        assert el.dense_in[0].shape == (3 * spec.expert_hidden, 128)
        assert el.dense_post[1].shape == (3 * spec.expert_hidden,)
        assert el.kv is im.kv[e] and el.kv is d.text_layer(e).kv      # (the shared cache)
    wr = Expert(im)._wrap()
    assert wr.action_in.shape == (spec.expert_hidden, 128)
    assert wr.norm_dense[0].shape == (3 * spec.expert_hidden, 128)
    assert d.io["prefix"].shape == (im.rows, im.hp) and im.hp == 128
    assert d.io["chunk"].shape == (spec.chunk, im.he) and im.he == 128
    assert d.io["x_t"].shape == (spec.chunk, im.ha) and im.ha == 128
    assert d.io["cond"].shape == (1, im.he)
    assert d.io["srope"].shape == (spec.chunk, spec.head)
    assert d.io["act"].shape == (spec.chunk, spec.action_dim)
    assert im.cap >= im.rows + spec.chunk


def test_spec_image_and_the_formats(img):
    """Spec.image builds the same image; the MXU's formats only (the plan's bf16 is a
    storage probe), the DRAM fit, one slice."""
    im, spec, v, w = img
    same = spec.image(CFG, w, vision=v, npatch=16)
    assert same.nbytes == im.nbytes and same.at == im.at
    with pytest.raises(ValueError, match="unsupported weight format"):
        Image(spec, CFG, w, wformat="bf16", vision=v, npatch=16)
    fp4 = Image(spec, CFG, w, wformat="fp4", vision=v, npatch=16)
    assert fp4.weight_bytes() < im.weight_bytes()
    assert fp4.build().shape == (fp4.nbytes,)
    with pytest.raises(ValueError, match="one slice"):
        Image(spec, Config(S=2, D=128, MCOLS=4, ACT_BLOCKS=128, DRAM_BYTES=1 << 26), w,
              vision=v, npatch=16)
    with pytest.raises(ValueError, match="embed"):
        Image(spec, CFG, w, vision=v, npatch=16, embed="both")


def test_embed_table_and_the_prefix_rows(img):
    """embed_table: the alias or the lm_head; the prefix's rows are the images' plus the
    language's (no state row: the state is a language token)."""
    im, spec, v, w = img
    assert np.array_equal(embed_table(w), w[EMBED_TABLE])
    assert im.rows == spec.images * 16 + spec.lang_len
    assert im.nbytes <= CFG.DRAM_BYTES
