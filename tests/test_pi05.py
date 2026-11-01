"""π0.5's numpy reference: its exact pieces and what the checkpoint's weights do to them.

No torch here: these are the reference's own checks (the lerobot oracle is
tools/pi05_hf.py). The tiny weights keep every shape rule of the checkpoint -- PaliGemma's
Gemma stack, the expert's PiGemma stack with **one** KV head and the 8:1 grouping, the
adaRMS norms' `dense` (a 3 * width linear), the biased projections -- but the counts.
"""
import math

import numpy as np
import pytest

from opentpu.llm import pi05

# a tiny Spec that keeps π0.5's structure: 4 query heads over 1 KV head of 8, the expert
# half the text width, GeGLU MLPs, 3 image slots of 4 tokens, a 5-token prompt
TINY = dict(hidden=32, expert_hidden=16, intermediate=48, expert_intermediate=32,
            heads=4, kv_heads=1, head=8, layers=2, expert_layers=2, eps=1e-6, chunk=6,
            steps=3, action_dim=4, state_dim=8, lang_len=5, images=3, image_tokens=4,
            min_period=0.004, max_period=4.0)
VOCAB = 47
TEXT = "paligemma.model.language_model."
EXP = "gemma_expert.model."


@pytest.fixture
def tiny():
    rng = np.random.default_rng(7)
    s = pi05.Spec(**TINY)
    w = {}
    for i in range(s.layers):
        n = f"{TEXT}layers.{i}"
        w[f"{n}.input_layernorm.weight"] = rng.normal(0.1, 0.02, s.hidden)
        w[f"{n}.self_attn.q_proj.weight"] = rng.normal(0, 0.1, (s.heads * s.head, s.hidden))
        w[f"{n}.self_attn.k_proj.weight"] = rng.normal(0, 0.1, (s.kv_heads * s.head, s.hidden))
        w[f"{n}.self_attn.v_proj.weight"] = rng.normal(0, 0.1, (s.kv_heads * s.head, s.hidden))
        w[f"{n}.self_attn.o_proj.weight"] = rng.normal(0, 0.1, (s.hidden, s.heads * s.head))
        w[f"{n}.post_attention_layernorm.weight"] = rng.normal(0.1, 0.02, s.hidden)
        w[f"{n}.mlp.gate_proj.weight"] = rng.normal(0, 0.1, (s.intermediate, s.hidden))
        w[f"{n}.mlp.up_proj.weight"] = rng.normal(0, 0.1, (s.intermediate, s.hidden))
        w[f"{n}.mlp.down_proj.weight"] = rng.normal(0, 0.1, (s.hidden, s.intermediate))
    w[f"{TEXT}norm.weight"] = rng.normal(0.1, 0.02, s.hidden)
    w["paligemma.lm_head.weight"] = rng.normal(0, 0.1, (VOCAB, s.hidden))
    w["paligemma.model.language_model.embed_tokens.weight"] = w["paligemma.lm_head.weight"]
    for i in range(s.expert_layers):
        n = f"{EXP}layers.{i}"
        # PiGemma's norms have no gain: a `dense` 3 * width linear (scale, shift, gate)
        w[f"{n}.input_layernorm.dense.weight"] = rng.normal(0, 0.05, (3 * s.expert_hidden,
                                                                     s.expert_hidden))
        w[f"{n}.input_layernorm.dense.bias"] = rng.normal(0, 0.05, 3 * s.expert_hidden)
        w[f"{n}.post_attention_layernorm.dense.weight"] = rng.normal(
            0, 0.05, (3 * s.expert_hidden, s.expert_hidden))
        w[f"{n}.post_attention_layernorm.dense.bias"] = rng.normal(0, 0.05, 3 * s.expert_hidden)
        w[f"{n}.self_attn.q_proj.weight"] = rng.normal(0, 0.1, (s.heads * s.head,
                                                                s.expert_hidden))
        w[f"{n}.self_attn.k_proj.weight"] = rng.normal(0, 0.1, (s.kv_heads * s.head,
                                                                s.expert_hidden))
        w[f"{n}.self_attn.v_proj.weight"] = rng.normal(0, 0.1, (s.kv_heads * s.head,
                                                                s.expert_hidden))
        w[f"{n}.self_attn.o_proj.weight"] = rng.normal(0, 0.1, (s.expert_hidden,
                                                                s.heads * s.head))
        w[f"{n}.mlp.gate_proj.weight"] = rng.normal(0, 0.1, (s.expert_intermediate,
                                                             s.expert_hidden))
        w[f"{n}.mlp.up_proj.weight"] = rng.normal(0, 0.1, (s.expert_intermediate,
                                                           s.expert_hidden))
        w[f"{n}.mlp.down_proj.weight"] = rng.normal(0, 0.1, (s.expert_hidden,
                                                             s.expert_intermediate))
    w[f"{EXP}norm.dense.weight"] = rng.normal(0, 0.05, (3 * s.expert_hidden, s.expert_hidden))
    w[f"{EXP}norm.dense.bias"] = rng.normal(0, 0.05, 3 * s.expert_hidden)
    w["action_in_proj.weight"] = rng.normal(0, 0.1, (s.expert_hidden, s.action_dim))
    w["action_in_proj.bias"] = rng.normal(0, 0.1, s.expert_hidden)
    w["action_out_proj.weight"] = rng.normal(0, 0.1, (s.action_dim, s.expert_hidden))
    w["action_out_proj.bias"] = rng.normal(0, 0.1, s.action_dim)
    w["time_mlp_in.weight"] = rng.normal(0, 0.1, (s.expert_hidden, s.expert_hidden))
    w["time_mlp_in.bias"] = rng.normal(0, 0.1, s.expert_hidden)
    w["time_mlp_out.weight"] = rng.normal(0, 0.1, (s.expert_hidden, s.expert_hidden))
    w["time_mlp_out.bias"] = rng.normal(0, 0.1, s.expert_hidden)
    return pi05.Reference(s, w)


def rel(a, b):
    d = np.linalg.norm(np.asarray(a, np.float64) - b, axis=-1)
    n = np.linalg.norm(b, axis=-1)
    return float(np.max(d / np.maximum(n, 1e-30)))


# ---- the pieces ----------------------------------------------------------------

def test_gemma_norm_scales_by_one_plus_the_gain():
    """Gemma's RMSNorm multiplies the unit-RMS rows by `1 + w`, not by `w`: a zero gain is
    the identity's norm, the checkpoints' gains sit near zero."""
    x = np.array([[3.0, 4.0], [1.0, 1.0]], np.float32)
    unit = pi05.rmsnorm_unit(x, 1e-6)
    assert np.allclose(np.sqrt((unit ** 2).mean(-1)), 1.0, atol=1e-6)
    assert np.allclose(pi05.gemma_norm(x, np.zeros(2, np.float32), 1e-6), unit, atol=1e-6)
    doubled = pi05.gemma_norm(x, np.ones(2, np.float32), 1e-6)
    assert np.allclose(doubled, 2.0 * unit, atol=1e-6)


def test_ada_rmsnorm_is_scale_shift_gate_of_the_dense():
    """PiGemma's adaptive norm: the plain normalized rows through `(1 + scale)` and `shift`
    from the condition's `dense` linear, whose last third is the gate the residual uses."""
    rng = np.random.default_rng(11)
    w = rng.normal(0, 0.1, (24, 8)).astype(np.float32)
    b = rng.normal(0, 0.1, 24).astype(np.float32)
    x = rng.normal(size=(2, 3, 8)).astype(np.float32)
    cond = rng.normal(size=(2, 8)).astype(np.float32)
    y, gate = pi05.ada_rmsnorm(x, w, b, cond, 1e-6)
    mod = cond @ w.T + b
    scale, shift, g = np.split(mod, 3, axis=-1)
    want = pi05.rmsnorm_unit(x, 1e-6) * (1.0 + scale[:, None, :]) + shift[:, None, :]
    assert np.allclose(y, want, atol=1e-6)
    assert gate.shape == (2, 1, 8)
    assert np.allclose(gate[:, 0], g, atol=1e-6)
    # the gate only gates the residual: a zero gate leaves the row alone
    assert np.allclose(pi05.gated(x, y, np.zeros_like(gate)), x, atol=1e-6)


def test_geglu_is_the_gelu_tanh_product():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(1, 3, 6)).astype(np.float32)
    gate = rng.normal(0, 0.3, (5, 6)).astype(np.float32)
    up = rng.normal(0, 0.3, (5, 6)).astype(np.float32)
    down = rng.normal(0, 0.3, (6, 5)).astype(np.float32)
    want = (pi05.gelu_pytorch_tanh(x @ gate.T) * (x @ up.T)) @ down.T
    assert np.allclose(pi05.geglu(x, gate, up, down), want, atol=1e-6)


def test_time_embedding_feeds_the_condition_not_the_rows(tiny):
    """`embed_suffix`: the noisy chunk through `action_in_proj`, the step's time through the
    two `time_mlp`s and silu, which is the adaRMS condition -- it is not added to the rows."""
    s = tiny.spec
    rng = np.random.default_rng(17)
    x = rng.normal(size=(1, s.chunk, s.action_dim)).astype(np.float32)
    rows, cond = tiny.embed_suffix(x, np.array([0.25], np.float32))
    assert rows.shape == (1, s.chunk, s.expert_hidden)
    assert cond.shape == (1, 1, s.expert_hidden)
    assert np.allclose(rows, x @ tiny.w["action_in_proj.weight"].T
                       + tiny.w["action_in_proj.bias"], atol=1e-6)
    t = pi05.time_embedding(np.array([0.25], np.float64), s.expert_hidden,
                            s.min_period, s.max_period)
    h = pi05.silu(t @ tiny.w["time_mlp_in.weight"].T + tiny.w["time_mlp_in.bias"])
    want = pi05.silu(h @ tiny.w["time_mlp_out.weight"].T + tiny.w["time_mlp_out.bias"])
    assert np.allclose(cond[0, 0], want[0], atol=1e-5)


# ---- the prefix ----------------------------------------------------------------

def test_embed_prefix_orders_images_then_language_and_scales_the_language(tiny):
    """lerobot's `embed_prefix`: the image slots' 4-token rows (unscaled), then the
    prompt's tied-embedding rows scaled by `sqrt(hidden)` (Gemma's
    `GemmaScaledWordEmbedding`)."""
    s = tiny.spec
    rng = np.random.default_rng(19)
    imgs = [rng.normal(size=(1, s.image_tokens, s.hidden)).astype(np.float32)
            for _ in range(s.images)]
    ids = rng.integers(1, VOCAB, (1, s.lang_len))
    pad = np.ones((1, s.lang_len), bool)
    embs, pads = tiny.embed_prefix(ids, pad, imgs)
    n = s.images * s.image_tokens
    assert embs.shape == (1, n + s.lang_len, s.hidden)
    assert pads.shape == (1, n + s.lang_len) and pads.all()
    for i, im in enumerate(imgs):
        assert np.array_equal(embs[:, i * s.image_tokens:(i + 1) * s.image_tokens], im)
    table = tiny.w["paligemma.lm_head.weight"]
    want = table[ids] * np.float32(math.sqrt(s.hidden))
    assert np.allclose(embs[:, n:], want, atol=1e-5)


def test_embed_prefix_hides_a_missing_camera(tiny):
    """A slot whose mask is 0 keeps its rows in the sequence (the pad hides them): the
    rows are present, their pad false."""
    s = tiny.spec
    rng = np.random.default_rng(21)
    imgs = [rng.normal(size=(1, s.image_tokens, s.hidden)).astype(np.float32)
            for _ in range(s.images)]
    ids = rng.integers(1, VOCAB, (1, s.lang_len))
    masks = [np.array([True]), np.array([False]), np.array([True])]
    _, pads = tiny.embed_prefix(ids, np.ones((1, s.lang_len), bool), imgs, masks)
    i = 1 * s.image_tokens
    assert not pads[:, i:i + s.image_tokens].any()
    assert pads[:, :s.image_tokens].all()


def test_prefix_positions_causal_and_cache_shapes(tiny):
    s = tiny.spec
    rng = np.random.default_rng(23)
    imgs = [rng.normal(size=(1, s.image_tokens, s.hidden)).astype(np.float32)
            for _ in range(s.images)]
    ids = rng.integers(1, VOCAB, (1, s.lang_len))
    pad = np.ones((1, s.lang_len), bool)
    pad[:, -2:] = False                            # a right-padded prompt
    embs, pads = tiny.embed_prefix(ids, pad, imgs)
    cache, pos, out = tiny.prefix(embs, pads)
    n = embs.shape[1]
    assert len(cache) == s.layers
    assert np.array_equal(pos, (np.cumsum(pads, 1) - 1))    # pads do not advance a position
    assert out.shape == (1, n, s.hidden)
    for k, v in cache:
        assert k.shape == v.shape == (1, n, s.kv_heads, s.head)


def test_padded_tokens_are_invisible(tiny):
    """A padded prompt token's embedding is nobody's input: moving it far away leaves every
    read row -- the cache's masked keys and the final norm -- unchanged."""
    s = tiny.spec
    rng = np.random.default_rng(29)
    imgs = [rng.normal(size=(1, s.image_tokens, s.hidden)).astype(np.float32)
            for _ in range(s.images)]
    ids = rng.integers(1, VOCAB, (1, s.lang_len))
    pad = np.ones((1, s.lang_len), bool)
    pad[:, -2:] = False
    embs, pads = tiny.embed_prefix(ids, pad, imgs)
    _, _, a = tiny.prefix(embs, pads)
    embs2 = embs.copy()
    embs2[:, -2:] *= 100.0                          # the padding rows' own outputs are junk
    _, _, b = tiny.prefix(embs2, pads)
    valid = pads[0]                                 # the rows anyone reads
    assert np.allclose(a[0, valid], b[0, valid], atol=1e-5)


# ---- the suffix ----------------------------------------------------------------

def test_denoise_step_shapes_and_the_cache_untouched(tiny):
    s = tiny.spec
    rng = np.random.default_rng(31)
    imgs = [rng.normal(size=(1, s.image_tokens, s.hidden)).astype(np.float32)
            for _ in range(s.images)]
    ids = rng.integers(1, VOCAB, (1, s.lang_len))
    pad = np.ones((1, s.lang_len), bool)
    embs, pads = tiny.embed_prefix(ids, pad, imgs)
    cache, _, _ = tiny.prefix(embs, pads)
    before = [(k.copy(), v.copy()) for k, v in cache]
    x = rng.normal(size=(1, s.chunk, s.action_dim)).astype(np.float32)
    v = tiny.denoise_step(cache, pads, x, np.array([0.5], np.float32))
    assert v.shape == (1, s.chunk, s.action_dim)
    assert all(np.array_equal(k, kb) and np.array_equal(vv, vb)
               for (k, vv), (kb, vb) in zip(cache, before, strict=True))
    v2 = tiny.denoise_step(cache, pads, x, np.array([0.5], np.float32))
    assert np.array_equal(v, v2)
    # the time drives the velosity through the adaRMS condition: a different step's time
    # is a different field
    assert not np.allclose(v, tiny.denoise_step(cache, pads, x, np.array([0.75], np.float32)))


def test_the_suffix_rows_are_bidirectional(tiny):
    """`att_masks = [1, 0, ..., 0]`: every suffix row sees every other suffix row, and every
    valid prefix row -- moving a later action row's input moves an earlier row's output."""
    s = tiny.spec
    rng = np.random.default_rng(37)
    imgs = [rng.normal(size=(1, s.image_tokens, s.hidden)).astype(np.float32)
            for _ in range(s.images)]
    ids = rng.integers(1, VOCAB, (1, s.lang_len))
    pad = np.ones((1, s.lang_len), bool)
    embs, pads = tiny.embed_prefix(ids, pad, imgs)
    cache, _, _ = tiny.prefix(embs, pads)
    x = rng.normal(size=(1, s.chunk, s.action_dim)).astype(np.float32)
    a = tiny.denoise_step(cache, pads, x, np.array([0.5], np.float32))
    x2 = x.copy()
    x2[:, -1] += 1.0                               # the last row only
    b = tiny.denoise_step(cache, pads, x2, np.array([0.5], np.float32))
    assert not np.allclose(a[:, 0], b[:, 0])        # the earlier row heard it


def test_sample_actions_reaches_a_deterministic_chunk(tiny):
    s = tiny.spec
    rng = np.random.default_rng(41)
    imgs = [rng.normal(size=(1, s.image_tokens, s.hidden)).astype(np.float32)
            for _ in range(s.images)]
    ids = rng.integers(1, VOCAB, (1, s.lang_len))
    pad = np.ones((1, s.lang_len), bool)
    noise = rng.normal(size=(1, s.chunk, s.action_dim)).astype(np.float32)
    out = tiny.sample_actions(ids, pad, imgs, None, noise)
    assert out.shape == (1, s.chunk, s.action_dim) and np.isfinite(out).all()
    assert np.array_equal(out, tiny.sample_actions(ids, pad, imgs, None, noise))
    assert float(np.linalg.norm(out - noise)) > 1e-4


# ---- the vision stage (SigLIP and the projector) --------------------------------

# a tiny VisionSpec that keeps the tower's rules: 3 heads of 4, the patch conv's
# (channels, kh, kw) window, the learned raster position table, a biased projector
VTINY = dict(hidden=12, heads=3, head=4, layers=2, intermediate=24, channels=2,
             patch=2, image_size=8, act="gelu_pytorch_tanh", ln_eps=1e-6, text_hidden=20)


@pytest.fixture
def vtiny():
    return craft_vision(np.random.default_rng(43), pi05.VisionSpec(**VTINY))


def craft_vision(rng, s):
    """A tower's weights for `s`: the patch conv, the raster position table, the layers'
    biassed projections and LayerNorms, the post-LayerNorm and the biassed projector."""
    P = pi05.VisionReference.BASE
    w = {}
    w[f"{P}embeddings.patch_embedding.weight"] = \
        rng.normal(0, 0.2, (s.hidden, s.channels, s.patch, s.patch))
    w[f"{P}embeddings.patch_embedding.bias"] = rng.normal(0, 0.05, s.hidden)
    n_side = s.image_size // s.patch
    w[f"{P}embeddings.position_embedding.weight"] = rng.normal(0, 0.05,
                                                               (n_side ** 2, s.hidden))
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
    w[pi05.VisionReference.PROJ + "weight"] = rng.normal(0, 0.1, (s.text_hidden, s.hidden))
    w[pi05.VisionReference.PROJ + "bias"] = rng.normal(0, 0.05, s.text_hidden)
    return pi05.VisionReference(s, w)


def test_patch_conv_matches_the_window_loop(vtiny):
    """The checkpoint's [hidden, ch, patch, patch] conv read as one matmul over the
    windows in the same (c, kh, kw) order, then the learned raster position."""
    s = vtiny.spec
    rng = np.random.default_rng(47)
    pv = rng.uniform(-1, 1, (1, s.channels, s.image_size, s.image_size)).astype(np.float32)
    grid = s.image_size // s.patch
    kernel = vtiny.w[pi05.VisionReference.BASE + "embeddings.patch_embedding.weight"]
    seg = vtiny.w[pi05.VisionReference.BASE + "embeddings.patch_embedding.bias"]
    pos = vtiny.w[pi05.VisionReference.BASE + "embeddings.position_embedding.weight"]
    embs = vtiny.embeddings(pv)
    for i in range(grid):
        for j in range(grid):
            want = seg.copy()
            for c in range(s.channels):
                for kh in range(s.patch):
                    for kw in range(s.patch):
                        want = want + kernel[:, c, kh, kw] * pv[0, c, i * s.patch + kh,
                                                                j * s.patch + kw]
            t = i * grid + j
            assert np.allclose(embs[0, t] - pos[t], want, atol=1e-4)


def test_the_projector_adds_its_bias(vtiny):
    s = vtiny.spec
    rng = np.random.default_rng(53)
    x = rng.normal(size=(2, 4, s.hidden)).astype(np.float32)
    want = x @ vtiny.w[pi05.VisionReference.PROJ + "weight"].T \
        + vtiny.w[pi05.VisionReference.PROJ + "bias"]
    assert np.allclose(vtiny.project(x), want, atol=1e-6)


def test_a_single_layer_tower_matches_the_formulas():
    """One layer, both paths: LayerNorm (gain and bias), biassed q/k/v projections, full
    bidirectional attention, the biassed projection and residual, LayerNorm -> fc1 ->
    gelu_pytorch_tanh -> fc2 -> residual, then the post-LayerNorm."""
    s = pi05.VisionSpec(**dict(VTINY, layers=1))
    v = craft_vision(np.random.default_rng(59), s)
    rng = np.random.default_rng(59)
    pv = rng.uniform(-1, 1, (1, s.channels, s.image_size, s.image_size)).astype(np.float32)
    P = pi05.VisionReference.BASE + "encoder.layers.0"
    x = v.embeddings(pv)
    n = x.shape[1]
    h = pi05.layer_norm(x, v.w[f"{P}.layer_norm1.weight"], v.w[f"{P}.layer_norm1.bias"],
                        s.ln_eps)
    q, k, vv = [(h @ v.w[f"{P}.self_attn.{p}_proj.weight"].T
                 + v.w[f"{P}.self_attn.{p}_proj.bias"]).reshape(1, n, s.heads, s.head)
                for p in ("q", "k", "v")]
    o = pi05.attend(q, k, vv, np.ones((1, n, n), bool), s.head)
    o = o @ v.w[f"{P}.self_attn.out_proj.weight"].T + v.w[f"{P}.self_attn.out_proj.bias"]
    x1 = x + o
    h2 = pi05.layer_norm(x1, v.w[f"{P}.layer_norm2.weight"], v.w[f"{P}.layer_norm2.bias"],
                         s.ln_eps)
    ff = pi05.gelu_pytorch_tanh(h2 @ v.w[f"{P}.mlp.fc1.weight"].T + v.w[f"{P}.mlp.fc1.bias"])
    x2 = x1 + ff @ v.w[f"{P}.mlp.fc2.weight"].T + v.w[f"{P}.mlp.fc2.bias"]
    want = pi05.layer_norm(x2, v.w[pi05.VisionReference.BASE + "post_layernorm.weight"],
                           v.w[pi05.VisionReference.BASE + "post_layernorm.bias"], s.ln_eps)
    assert np.allclose(v.tower(pv), want, atol=1e-5)


def test_the_tower_attends_bidirectionally(vtiny):
    """SigLIP: no causal mask. Moving the first patch moves every other patch's row."""
    s = vtiny.spec
    rng = np.random.default_rng(61)
    pv = rng.uniform(-1, 1, (1, s.channels, s.image_size, s.image_size)).astype(np.float32)
    a = vtiny.tower(pv)
    pv2 = pv.copy()
    pv2[0, :, :s.patch, :s.patch] += 1.0            # the first patch only
    b = vtiny.tower(pv2)
    assert not np.allclose(a[0, 0], b[0, 0])
    assert not np.allclose(a[0, -1], b[0, -1])     # (it attended back to the first)


def test_the_forward_is_tower_then_projector(vtiny):
    s = vtiny.spec
    rng = np.random.default_rng(67)
    pv = rng.uniform(-1, 1, (2, s.channels, s.image_size, s.image_size)).astype(np.float32)
    out = vtiny.forward(pv)
    assert out.shape == (2, (s.image_size // s.patch) ** 2, s.text_hidden)
    assert np.allclose(out, vtiny.project(vtiny.tower(pv)), atol=0)


# ---- the host's preprocessing ---------------------------------------------------

def test_resize_with_pad_centered_pads_both_sides():
    """openpi's `resize_with_pad_torch`: the aspect kept, the result padded to the
    **center** -- 400x300 keeps the height and gets equal left/right margins (SmolVLA's
    `resize_with_pad` pads left and top only)."""
    rng = np.random.default_rng(71)
    px = rng.uniform(0, 1, (3, 400, 300)).astype(np.float32)
    out = pi05.resize_with_pad_centered(px, 224, 224)
    assert out.shape == (3, 224, 224)
    # 400x300 at 224: ratio 400/224 -> 224 rows of 168 columns, 56 columns of padding
    assert np.allclose(out[:, :, :28], 0.0) and np.allclose(out[:, :, 224 - 28:], 0.0)
    assert not np.allclose(out[:, :, 28:196], 0.0)
    # a square is untouched
    sq = rng.uniform(0, 1, (3, 224, 224)).astype(np.float32)
    assert np.array_equal(pi05.resize_with_pad_centered(sq, 224, 224), sq)
    # an odd remainder: the extra row goes below (divmod's remainder to the far side)
    px = rng.uniform(0, 1, (3, 400, 400)).astype(np.float32)
    out = pi05.resize_with_pad_centered(px, 224, 224)
    assert out.shape == (3, 224, 224)


def test_resize_keeps_the_bilinear_half_pixel_centers():
    """align_corners=False: a 2x downsample of a ramp's two samples averages them (the
    half-pixel centers), it does not take the even index."""
    px = np.zeros((1, 2, 2), np.float32)
    px[0] = [[0.0, 1.0], [0.5, 1.0]]
    out = pi05.resize_with_pad_centered(px, 1, 1)
    assert np.isclose(out[0, 0, 0], 0.625, atol=1e-6)


def test_prepare_images_signs_the_range_and_the_missing_slot_is_minus_one():
    """`_preprocess_images`: [0, 1] (fp32 or uint8) -> SigLIP's [-1, 1]; a camera the batch
    lacks is `ones * -1`, already in range (never through `prepare_images`)."""
    rng = np.random.default_rng(73)
    px = rng.uniform(0, 1, (1, 3, 256, 256)).astype(np.float32)
    (out,) = pi05.prepare_images([px], (224, 224))
    assert out.shape == (3, 224, 224)
    assert out.min() >= -1.0 - 1e-6 and out.max() <= 1.0 + 1e-6
    u8 = (px[0] * 255).astype(np.uint8)
    (out8,) = pi05.prepare_images([u8], (224, 224))
    assert np.allclose(out8, out, atol=2e-2)   # (uint8's 1/255 quantum)
    img = pi05.empty_image((224, 224))
    assert img.shape == (3, 224, 224) and np.all(img == -1.0)


def test_discretize_state_is_openpi_bin_indices():
    """openpi's `PaligemmaTokenizer`: `np.digitize(x, linspace(-1, 1, 257)[:-1]) - 1`, the
    256 bins' indices (0 .. 255) -- monotone, 0 at the low end's bin."""
    x = np.array([-1.0, -0.5, 0.0, 0.5, 0.999, 1.0], np.float32)
    b = pi05.discretize_state(x)
    assert b.shape == x.shape and b.dtype.kind in "iu"
    assert b.min() >= 0 and b.max() <= 255
    assert np.all(np.diff(b) >= 0)
    assert b[-1] == pi05.discretize_state(np.array([1.0]))[0]
    edges = np.linspace(-1.0, 1.0, 257)[:-1]
    assert np.array_equal(b, np.digitize(x, edges) - 1)


def test_make_prompt_is_the_state_after_the_cleaned_task():
    p = pi05.make_prompt("pick_up\nthe cube", np.array([-1.0, 0.0, 1.0], np.float32))
    want = ("Task: pick up the cube, State: "
            f"{' '.join(map(str, pi05.discretize_state(np.array([-1.0, 0.0, 1.0]))))};\nAction: ")
    assert p == want
    assert p.endswith(";\nAction: ")


def test_unnormalize_actions_inverts_the_normalizer():
    stats = {"action_mean": np.array([0.5, -0.25], np.float32),
             "action_std": np.array([2.0, 0.5], np.float32)}
    x = np.array([[1.0, -1.0], [0.0, 0.0]], np.float32)
    y = pi05.unnormalize_actions(x, stats)
    assert np.allclose(y, x * stats["action_std"][None] + stats["action_mean"][None],
                       atol=1e-6)
    # the padded columns past the real ones stay what they were
    wide = np.zeros((1, 4), np.float32)
    assert np.allclose(pi05.unnormalize_actions(wide, stats)[0, 2:], 0.0)


# ---- the pieces π0.5 reuses from SmolVLA at its own widths ----------------------

def test_apply_rope_at_head_dim_256():
    """The head's 256 channels pair (i, i + 128), each pair turned by `pos / 10000 **
    (2i/256)`: the first pair by the position itself, the last by a thousandth of it."""
    d = 256
    x = np.zeros((1, 1, 1, d), np.float32)
    x[0, 0, 0, 0] = 1.0                             # the pair (0, 128): the fastest
    x[0, 0, 0, d - 1] = -1.0                        # ... and the pair (127, 255): the slowest
    r = pi05.apply_rope(x, np.array([[4.0]]))
    assert np.isclose(r[0, 0, 0, 0], math.cos(4.0), atol=1e-5)
    assert np.isclose(r[0, 0, 0, d // 2], math.sin(4.0), atol=1e-5)
    slow = 4.0 / 10000.0 ** (254.0 / d)
    assert np.isclose(r[0, 0, 0, d - 1], -math.cos(slow), atol=1e-5)
    assert np.isclose(r[0, 0, 0, (d - 1) - d // 2], math.sin(slow), atol=1e-5)


def test_the_suffix_kinds_are_one_then_zeros():
    """`att_masks = [1] + [0] * (chunk - 1)`: within the chunk every row sees every row
    (and every earlier kind's block); the prefix is everyone's key too, so
    `denoise_step`'s concatenation gives a 50 x 50 fully open block."""
    chunk, prefix = 6, 4
    suffix = pi05.make_att_2d_masks(
        np.ones((1, chunk), bool),
        np.broadcast_to(np.array([1] + [0] * (chunk - 1), np.int64)[None], (1, chunk)))
    assert suffix[0, :, :].all()                    # bidirectional, not causal
    prefix_2d = np.ones((1, chunk, prefix), bool)
    mask = np.concatenate([prefix_2d, suffix], axis=2)
    assert mask.shape == (1, chunk, prefix + chunk) and mask.all()
    # a padded prefix row is not a key for anyone
    pad = np.ones((1, prefix), bool)
    pad[0, -1] = False
    mask = np.concatenate([np.broadcast_to(pad[:, None, :], (1, chunk, prefix)), suffix], 2)
    assert not mask[0, :, prefix - 1].any() and mask[0, :, :prefix - 1].all()
