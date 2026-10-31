"""SmolVLA's numpy reference: its exact pieces and what lerobot's weights do to them.

No torch here: these are the reference's own checks (a torch-checkpoint-identity check
lives where the oracle is, tools/smolvla_hf.py). The tiny weights are the policy's shapes
with a scale that keeps every rule (the heads' grouping, the cross layers' k/v projections
of the VLM's kv dims, the alternating) but the layer and head counts.
"""
import math

import numpy as np
import pytest

from opentpu.llm import smolvla

# a tiny Spec that keeps every shape rule of lerobot's SmolVLAConfig: 6 query heads / 2 kv of
# 16 the head, the expert 3/4 of the hidden, the cross layers' k/v the VLM's kv width in
TINY = dict(hidden=96, heads=6, kv_heads=2, head=16, intermediate=256, chunk=6, steps=8,
            state_dim=8, action_dim=4, lang_len=5, min_period=0.004, max_period=4.0,
            attention_bias=False, mlp_bias=False, attention_mode="cross_attn",
            self_attn_every_n=2, eps=1e-5)
TINY.update(expert_hidden=int(TINY["hidden"] * 0.75))
n2 = int(2 * TINY["expert_hidden"] / 3)
TINY["expert_intermediate"] = 256 * ((int(4 * n2) + 255) // 256)
TINY["layers"] = TINY["expert_layers"] = 4
VOCAB = 41


@pytest.fixture
def tiny():
    rng = np.random.default_rng(7)
    s = smolvla.Spec(**TINY)
    w = {}
    for kind in ("vlm.model.text_model", "vlm_with_expert.lm_expert"):
        is_vlm = kind == "vlm.model.text_model"
        layers = s.layers if is_vlm else s.expert_layers
        hid = s.hidden if is_vlm else s.expert_hidden
        heads, kv, head = s.heads, s.kv_heads, s.head   # both stacks keep the VLM's counts
        inter = s.intermediate if is_vlm else s.expert_intermediate
        for i in range(layers):
            n = f"{kind}.layers.{i}"
            w[f"{n}.input_layernorm.weight"] = rng.normal(1, 0.02, hid)
            w[f"{n}.self_attn.q_proj.weight"] = rng.normal(0, 0.02, (heads * head, hid))
            w[f"{n}.self_attn.k_proj.weight"] = rng.normal(0, 0.02, (kv * head, hid))
            w[f"{n}.self_attn.v_proj.weight"] = rng.normal(0, 0.02, (kv * head, hid))
            w[f"{n}.self_attn.o_proj.weight"] = rng.normal(0, 0.02, (hid, heads * head))
            w[f"{n}.post_attention_layernorm.weight"] = rng.normal(1, 0.02, hid)
            w[f"{n}.mlp.gate_proj.weight"] = rng.normal(0, 0.02, (inter, hid))
            w[f"{n}.mlp.up_proj.weight"] = rng.normal(0, 0.02, (inter, hid))
            w[f"{n}.mlp.down_proj.weight"] = rng.normal(0, 0.02, (hid, inter))
        w[f"{kind}.norm.weight"] = rng.normal(1, 0.02, hid)
    w["vlm.model.text_model.embed_tokens.weight"] = rng.normal(0, 0.02, (VOCAB, s.hidden))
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
    # the cross layers' k/v projections: the expert's kv width in to the VLM's kv width out
    # (lerobot rebuilds them nn.Linear(num_key_value_heads * head_dim -> ...)
    for i in range(s.expert_layers):
        if s.self_attn_every_n and i % s.self_attn_every_n == 0:
            continue
        w[f"vlm_with_expert.lm_expert.layers.{i}.self_attn.k_proj.weight"] = \
            rng.normal(0, 0.02, (s.kv_heads * s.head, s.kv_heads * s.head))
        w[f"vlm_with_expert.lm_expert.layers.{i}.self_attn.v_proj.weight"] = \
            rng.normal(0, 0.02, (s.kv_heads * s.head, s.kv_heads * s.head))
    return smolvla.Reference(s, w)


def rel(a, b):
    d = np.linalg.norm(np.asarray(a, np.float64) - b, axis=-1)
    n = np.linalg.norm(b, axis=-1)
    return float(np.max(d / np.maximum(n, 1e-30)))


def test_time_embedding_is_the_formula():
    time = np.array([0.0, 1.0], np.float32)
    t = smolvla.time_embedding(time, 12, 0.004, 4.0)
    assert t.shape == (2, 1, 12)
    assert np.allclose(t[0, 0, :6], 0.0) and np.allclose(t[0, 0, 6:], 1.0)     # time 0
    fraction = np.linspace(0.0, 1.0, 6)
    period = 0.004 * (4.0 / 0.004) ** fraction
    want_sin = np.sin(1.0 / period * 2 * math.pi)
    want_cos = np.cos(1.0 / period * 2 * math.pi)
    assert np.allclose(t[1, 0, :6], want_sin, atol=1e-6)
    assert np.allclose(t[1, 0, 6:], want_cos, atol=1e-6)


def test_make_att_2d_masks_kinds():
    pad = np.ones((1, 6), bool)
    # [[1 1 1 1 1 1]]: pure causal
    m = smolvla.make_att_2d_masks(pad, np.array([[1, 1, 1, 1, 1, 1]]))
    assert np.array_equal(m[0], np.tril(np.ones((6, 6), bool)))
    # [[0 0 0 1 1 1]]: the prefix shares, the suffix causal and closed
    m = smolvla.make_att_2d_masks(pad, np.array([[0, 0, 0, 1, 1, 1]]))
    assert not m[0, 0, 3]           # the prefix's kind 0 cannot see the kind 1's
    assert not m[0, 1, 3]
    assert m[0, 3, 3]
    assert m[0, 4, 3]               # the first suffix token is visible to the later ones
    assert m[0, 4, 2]               # ... and so is everything before the boundary
    # padding hides away everywhere
    pad2 = np.array([[True, True, False, True, True, True]])
    m = smolvla.make_att_2d_masks(pad2, np.array([[0, 0, 0, 0, 0, 0]]))
    assert not m[0, :, 2].any() and not m[0, 2, :].any()


def test_apply_rope_rotates_the_first_pair():
    # head 16: frequency 0 at the channels (0, 8) with timescale 1 (theta = the position)
    d = 16
    x = np.zeros((1, 1, 1, d), np.float32)
    x[0, 0, 0, 0] = 1.0
    r = smolvla.apply_rope(x, np.array([[3.0]]))
    theta = 3.0
    assert np.isclose(r[0, 0, 0, 0], math.cos(theta), atol=1e-6)
    assert np.isclose(r[0, 0, 0, 8], math.sin(theta), atol=1e-6)
    # a null rotation preserves the vector exactly
    rng = np.random.default_rng(3)
    x2 = rng.normal(size=(1, 1, 2, d)).astype(np.float32)
    r0 = smolvla.apply_rope(x2, np.zeros((1, 1), np.float32))
    assert np.allclose(r0, x2, atol=1e-6)


def test_euler_reaches_the_actions_of_a_linear_field():
    """The flow's own schedule: dt = -1/num_steps, the step k at 1.0 + k * dt, the update
    x += dt * v. With the field's exact velocity (the noise - the actions), an euler
    integration drives x_1 = noise to x_0 = actions."""
    rng = np.random.default_rng(5)
    noise = rng.normal(size=(2, 8, 4)).astype(np.float32)
    actions = rng.normal(size=(2, 8, 4)).astype(np.float32)
    x = smolvla.euler(lambda x, t: noise - actions, noise, 10)
    assert rel(x, actions) < 1e-5


def test_prefix_positions_and_pads(tiny):
    s = tiny.spec
    rng = np.random.default_rng(11)
    B = 1
    lang = rng.integers(1, VOCAB, (B, s.lang_len))
    pad = np.ones((B, s.lang_len), bool)
    state = rng.normal(size=(B, s.state_dim)).astype(np.float32)
    embs, pads, att = tiny.embed_prefix(lang, pad, state)
    assert embs.shape == (B, s.lang_len + 1, s.hidden)
    assert att.tolist() == [0] * s.lang_len + [1]
    cache, pos = tiny.prefix(embs, pads, att)
    assert len(cache) == s.layers
    assert np.array_equal(pos, np.arange(s.lang_len + 1)[None])
    for k, v in cache:
        assert k.shape == v.shape == (B, s.lang_len + 1, s.kv_heads, s.head)


def test_padded_tokens_are_invisible(tiny):
    """A padded language token's embedding is nobody's output: going it far away does not
    move anything that is read (its K/V are in the cache, never as a masked key; its row is
    a masked query, its output never read)."""
    s = tiny.spec
    rng = np.random.default_rng(13)
    B = 1
    lang = rng.integers(1, VOCAB, (B, s.lang_len))
    lang[:, -2:] = 0                                  # the padding ids
    lpad = np.ones((B, s.lang_len), bool)
    lpad[:, -2:] = False
    state = rng.normal(size=(B, s.state_dim)).astype(np.float32)
    noise = rng.normal(size=(B, s.chunk, s.action_dim)).astype(np.float32)
    def run():
        embs, pads, att = tiny.embed_prefix(lang, lpad, state)
        return tiny.sample_actions(embs, pads, att, noise)
    a = run()
    embs2, pads, att = tiny.embed_prefix(lang, lpad, state)
    embs2[:, 3:5] *= 100.0                            # the padding rows' embeddings
    cache, _ = tiny.prefix(embs2, pads, att)
    b = tiny.sample_actions(embs2, pads, att, noise)
    assert np.array_equal(a, b)


def test_denoise_step_shapes_and_cache_untouched(tiny):
    s = tiny.spec
    rng = np.random.default_rng(17)
    B = 2
    lang = rng.integers(1, VOCAB, (B, s.lang_len))
    state = rng.normal(size=(B, s.state_dim)).astype(np.float32)
    embs, pads, att = tiny.embed_prefix(lang, np.ones((B, s.lang_len), bool), state)
    cache, _ = tiny.prefix(embs, pads, att)
    pk, pv = cache[0]
    x = rng.normal(size=(B, s.chunk, s.action_dim)).astype(np.float32)
    v = tiny.denoise_step(cache, pads, x, np.full(B, 0.5, np.float32))
    assert v.shape == (B, s.chunk, s.action_dim)
    v2 = tiny.denoise_step(cache, pads, x, np.full(B, 0.5, np.float32))
    assert np.array_equal(v, v2)                       # deterministic, the cache untouched
    v_odd = tiny.denoise_step(cache, pads, x, np.full(B, 0.51, np.float32))
    assert not np.array_equal(v, v_odd)


def test_sinusoidal_and_suffix_fuse_time_and_actions(tiny):
    s = tiny.spec
    rng = np.random.default_rng(19)
    B = 1
    x = rng.normal(size=(B, s.chunk, s.action_dim)).astype(np.float32)
    embs, pad = tiny.embed_suffix(x, np.array([0.25], np.float32))
    assert embs.shape == (B, s.chunk, s.expert_hidden)
    assert not np.allclose(embs[0, 0], embs[0, 1])     # the action rows differ per step ...
    # ... while the time's part of each row is the step's only difference: the same step at
    # the same time keeps the row (the oracle agrees, tools/smolvla_hf.py)
    embs2, _ = tiny.embed_suffix(x, np.array([0.25], np.float32))
    assert np.array_equal(embs, embs2)


def test_sample_actions_on_tiny_reaches_the_chunk(tiny):
    s = tiny.spec
    rng = np.random.default_rng(23)
    B = 1
    lang = rng.integers(1, VOCAB, (B, s.lang_len))
    state = rng.normal(size=(B, s.state_dim)).astype(np.float32)
    embs, pads, att = tiny.embed_prefix(lang, np.ones((B, s.lang_len), bool), state)
    noise = rng.normal(size=(B, s.chunk, s.action_dim)).astype(np.float32)
    out = tiny.sample_actions(embs, pads, att, noise)
    assert out.shape == (B, s.chunk, s.action_dim)
    assert np.isfinite(out).all()
    # the same noise again gives the same chunk: the denoising is deterministic
    out2 = tiny.sample_actions(embs, pads, att, noise)
    assert np.array_equal(out, out2)
    # and the chunk moves away from the noise (the velocity is not zero)
    assert float(np.linalg.norm(out - noise)) > 1e-3


# ---- the vision stage (the SigLIP tower and the connector) --------------------------

# a tiny VisionSpec that keeps the tower's shape rules: 3 heads of 4, the patch conv's
# (channels, kh, kw) window, the NaViT buckets at image_size // patch a side and the
# pixel_shuffle's scale**2 regroup of the 4x4 grid into 4 tokens
VTINY = dict(hidden=12, heads=3, head=4, layers=2, intermediate=24, channels=1,
             patch=2, image_size=8, act="gelu_pytorch_tanh", ln_eps=1e-6, scale=2)
TEXT_HIDDEN = 8


@pytest.fixture
def vtiny():
    rng = np.random.default_rng(29)
    s = smolvla.VisionSpec(**VTINY)
    w = {}
    P = "vlm.model.vision_model."
    w[f"{P}embeddings.patch_embedding.weight"] = \
        rng.normal(0, 0.2, (s.hidden, s.channels, s.patch, s.patch))
    w[f"{P}embeddings.patch_embedding.bias"] = rng.normal(0, 0.05, s.hidden)
    n_side = s.image_size // s.patch
    w[f"{P}embeddings.position_embedding.weight"] = rng.normal(0, 0.05, (n_side ** 2, s.hidden))
    for i in range(s.layers):
        n = f"{P}encoder.layers.{i}"
        w[f"{n}.layer_norm1.weight"] = rng.normal(1, 0.02, s.hidden)
        w[f"{n}.layer_norm1.bias"] = rng.normal(0, 0.02, s.hidden)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            w[f"{n}.self_attn.{proj}.weight"] = rng.normal(0, 0.1, (s.hidden, s.hidden))
            w[f"{n}.self_attn.{proj}.bias"] = rng.normal(0, 0.05, s.hidden)
        w[f"{n}.layer_norm2.weight"] = rng.normal(1, 0.02, s.hidden)
        w[f"{n}.layer_norm2.bias"] = rng.normal(0, 0.02, s.hidden)
        w[f"{n}.mlp.fc1.weight"] = rng.normal(0, 0.1, (s.intermediate, s.hidden))
        w[f"{n}.mlp.fc1.bias"] = rng.normal(0, 0.05, s.intermediate)
        w[f"{n}.mlp.fc2.weight"] = rng.normal(0, 0.1, (s.hidden, s.intermediate))
        w[f"{n}.mlp.fc2.bias"] = rng.normal(0, 0.05, s.hidden)
    w[f"{P}post_layernorm.weight"] = rng.normal(1, 0.02, s.hidden)
    w[f"{P}post_layernorm.bias"] = rng.normal(0, 0.02, s.hidden)
    w["vlm.model.connector.modality_projection.proj.weight"] = \
        rng.normal(0, 0.02, (TEXT_HIDDEN, s.hidden * s.scale ** 2))
    return smolvla.VisionReference(s, w)


def test_gelu_pytorch_tanh_is_the_formula():
    x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0], np.float32)
    g = smolvla.gelu_pytorch_tanh(x)
    want = np.float32(0.5) * x * (np.float32(1.0) + np.tanh(
        np.float32(np.sqrt(2.0 / math.pi)) * (x + np.float32(0.044715) * x ** 3)))
    assert np.array_equal(g, want)
    # roughly the erf gelu away from 0, and a hand value
    erf = 0.5 * x * np.asarray(1.0 + np.array([math.erf(v / math.sqrt(2)) for v in
                                               (-2.0, -0.5, 0.0, 0.5, 2.0)]), np.float32)
    assert float(np.abs(g - erf).max()) < 0.01


def test_patch_conv_matches_the_window_loop(vtiny):
    """The checkpoint's [hidden, ch, patch, patch] conv read as one matmul: the weight's
    row (c, kh, kw) against the windows laid out the same order."""
    s = vtiny.spec
    rng = np.random.default_rng(31)
    b, hp, wp = 2, 4, 4
    pv = rng.uniform(-1, 1, (b, s.channels, hp * s.patch, wp * s.patch)).astype(np.float32)
    kernel = vtiny.w["vlm.model.vision_model.embeddings.patch_embedding.weight"]
    seg = vtiny.w["vlm.model.vision_model.embeddings.patch_embedding.bias"]
    embs, _ = vtiny.embeddings(pv)
    pos = vtiny.w["vlm.model.vision_model.embeddings.position_embedding.weight"]
    for k in range(b):
        for i in range(hp):
            for j in range(wp):
                want = seg.copy()
                for c in range(s.channels):
                    for kh in range(s.patch):
                        for kw in range(s.patch):
                            want += kernel[:, c, kh, kw] * pv[k, c, i * s.patch + kh, j * s.patch + kw]
                # the full grid's Navi position ids: i, j bucketed at i, j
                assert np.allclose(embs[k, i * wp + j, :] - pos[i * wp + j], want, atol=1e-4)


def test_position_ids_the_na_vit_buckets(vtiny):
    """The embeddings add the position table at the bucketized fractional coordinates: a
    full grid's row/column step 1/n_side buckets the coordinate i at i; a masked grid's
    steps 1/nb rescale it (the tower cares only about the mask's true rows and columns),
    the padded coordinates keep position 0 (they are hidden keys anyway)."""
    s = vtiny.spec
    rng = np.random.default_rng(33)
    pv = rng.uniform(-1, 1, (1, s.channels, s.image_size, s.image_size)).astype(np.float32)
    grid = s.image_size // s.patch                      # 4
    pos = vtiny.w["vlm.model.vision_model.embeddings.position_embedding.weight"]
    kern = vtiny.w["vlm.model.vision_model.embeddings.patch_embedding.weight"]
    seg = vtiny.w["vlm.model.vision_model.embeddings.patch_embedding.bias"]
    x = pv.reshape(1, s.channels, grid, s.patch, grid, s.patch)
    x = x.transpose(0, 2, 4, 1, 3, 5).reshape(grid * grid, s.channels * s.patch * s.patch)
    conv = x @ kern.reshape(s.hidden, -1).T + seg        # the conv, without the positions
    embs, _ = vtiny.embeddings(pv)
    for i in range(grid):                               # full grid: bucket i
        for j in range(grid):
            assert np.allclose(embs[0, i * grid + j, :] - conv[i * grid + j], pos[i * grid + j],
                               atol=1e-5)
    # a masked grid: 3 of the 4 rows' first 2 columns; nb stays the mask's first row /
    # column's true count
    mask = np.zeros((1, grid, grid), bool)
    mask[0, :3, :2] = True
    embs_m, _ = vtiny.embeddings(pv, mask)
    bucket_h = [0, 1, 2]                                # i/3 against the 1/4 steps
    for i in range(3):
        for j in range(2):
            id_ = bucket_h[i] * grid + [0, 2][j]        # j/2: 0 then 2 (right of 0.5)
            assert np.allclose(embs_m[0, i * grid + j, :] - conv[i * grid + j], pos[id_],
                               atol=1e-5)
    for t in (2, 12, 14):                               # the padded patches: position 0
        assert np.allclose(embs_m[0, t, :] - conv[t], pos[0], atol=1e-5)


def test_pixel_shuffle_group_order():
    """transformers' SmolVLMConnector.pixel_shuffle's regroup: the 4x4 grid at scale 2
    becomes 4 tokens, token (e, c) the row-major 2x2 patch block's channels -- ids
    (2e*4+2c, +1) over ((2e+1)*4+2c, +1)."""
    v = np.arange(16, dtype=np.float32)[None, :, None]  # the tokens' ids as 1-wide rows
    out = smolvla.pixel_shuffle(v, 2)
    assert out.shape == (1, 4, 4)
    assert np.array_equal(out[0], np.array([[0, 1, 4, 5], [2, 3, 6, 7],
                                            [8, 9, 12, 13], [10, 11, 14, 15]], np.float32))


def test_tower_forward_shapes_and_determinism(vtiny):
    s = vtiny.spec
    rng = np.random.default_rng(35)
    pv = rng.uniform(-1, 1, (2, s.channels, s.image_size, s.image_size)).astype(np.float32)
    out = vtiny.forward(pv)
    assert out.shape == (2, (s.image_size // s.patch) ** 2 // s.scale ** 2, TEXT_HIDDEN)
    assert np.isfinite(out).all()
    assert np.array_equal(out, vtiny.forward(pv))       # deterministic
