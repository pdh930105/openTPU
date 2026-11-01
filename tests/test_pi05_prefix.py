"""π0.5's text stack's prefix run on the card (TextStack: prefix_kv + prefix_layer a layer
on the ISA simulator, int8 weights and operands, Gemma's RMSNorm `x * (1 + w)` and the GeGLU
MLP) against the numpy reference (Reference.prefix): the K/V cache's rows -- what the expert
reads -- every line the layers before it wrote. The real-sized stack's 36 programs trace for
the card. No cached checkpoint needed."""
import numpy as np
import pytest

from opentpu.llm.qwen3 import IsaBackend
from opentpu.llm.pi05 import Image, Prefix, Reference, Spec, TextStack, VisionSpec, \
    k_scale_bytes
from test_pi05_image import CFG, TINY, VTINY, tiny_weights

CAP = 128          # (a whole D block: the attention's K)
ROWS = 16


@pytest.fixture(scope="module")
def tiny():
    spec, v, w = tiny_weights()
    w = {k: np.asarray(a, np.float32) for k, a in w.items()}
    im = Image(spec, CFG, w, cap=CAP, vision=v, rows=ROWS, npatch=16)
    be = IsaBackend(CFG, [im.build(w)])
    rng = np.random.default_rng(3)
    lang = rng.integers(1, 41, (1, spec.lang_len))
    lpad = np.ones((1, spec.lang_len), bool)
    lpad[:, -2:] = False                       # the padded language tokens
    imgs = [rng.normal(size=(1, 4, spec.hidden)).astype(np.float32) for _ in range(2)]
    L, pad, att, pos = Prefix(im).compose(be, w, lang, lpad, imgs)
    TextStack(im).run(be, L)
    ref = Reference(spec, w)
    embs, rpad = ref.embed_prefix(lang, lpad, imgs)
    cache, _pos, _out = ref.prefix(embs, rpad)
    return spec, im, be, cache, L, pad


def cache_rows(im, be, li, L):
    """The card's cache of layer li as (K, V) [kv_heads, L, head], dequantized: K's
    token-major int8 rows (an fp32 scale a token at d = D), V^T's int8 columns (a scale a
    token)."""
    spec, dp = im.spec, im.dp
    ksb = k_scale_bytes(dp, im.cfg.D)
    K = np.zeros((spec.kv_heads, L, spec.head), np.float32)
    V = np.zeros((spec.kv_heads, L, spec.head), np.float32)
    for h in range(spec.kv_heads):
        e = im.kv[li].heads[h]
        k = be.read(0, e["k"], im.cap * dp).view(np.int8).reshape(im.cap, dp)
        ks = be.read(0, e["ks"], im.cap * ksb).view(np.float32)
        vt = be.read(0, e["vt"], im.cap * dp).view(np.int8).reshape(dp, im.cap)
        vs = be.read(0, e["vs"], 4 * im.cap).view(np.float32)
        K[h] = k[:L, :spec.head].astype(np.float32) * ks[:L, None]
        V[h] = vt[:spec.head, :L].T.astype(np.float32) * vs[:L, None]
    return K, V


def _cos(a, b):
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def test_the_caches_are_the_reference_s(tiny):
    """Every layer's K/V rows are the reference's prefix cache's (fp32) to within int8's
    error: every row the expert reads (the pads hold) at cosine >= 0.999, and within a few
    percent of the cache's scale.

    A padded row is the exception, and unread: its query's keys are all masked, so the
    reference's float32 softmax over all-BIG_NEG scores is uniform over the cache while the
    card's has no key at all to average -- and the row is masked out of every other query's
    attention (the pads), so nothing reads it."""
    spec, im, be, cache, L, pad = tiny
    for li in range(spec.layers):
        rk = cache[li][0][0].transpose(1, 0, 2)[:, pad]    # [kv_heads, L, head]
        rv = cache[li][1][0].transpose(1, 0, 2)[:, pad]
        K, V = cache_rows(im, be, li, L)
        for name, got, want in (("K", K[:, pad], rk), ("V", V[:, pad], rv)):
            c = _cos(got, want)
            assert c.min() >= 0.999, f"layer {li} {name}: cosine {c.min()}"
            err = np.abs(got - want).max() / np.abs(want).max()
            assert err < 0.05, f"layer {li} {name}: relative error {err}"
    final = be.read(0, im.io["prefix"], 4 * im.rows * im.hp).view(np.float32)
    assert np.isfinite(final).all()                     # (a padded row's 0/0 is no NaN)


def test_the_prefix_s_positions_and_masks(tiny):
    """compose: the rows are the images' then the language's (sqrt(hidden)-scaled, the tied
    table's gather), the pads and kinds the reference's, the positions the cumsum's, and the
    suffix's RoPE rows at the prefix's offset."""
    spec, im, be, _cache, L, pad = tiny
    rope = be.read(0, im.io["rope"], 4 * im.rows * spec.head).view(np.float32) \
        .reshape(im.rows, spec.head)
    assert rope.shape == (im.rows, spec.head)
    assert np.isfinite(rope).all()
    srope = be.read(0, im.io["srope"], 4 * spec.chunk * spec.head).view(np.float32) \
        .reshape(spec.chunk, spec.head)
    P = int(pad.sum())
    assert srope.shape == (spec.chunk, spec.head)
    # the suffix's positions are P + r (the reference's prefix offsets + arange)
    d2 = spec.head // 2
    ts = 10000.0 ** ((2.0 / spec.head) * np.arange(d2, dtype=np.float64))
    rad = (P + np.arange(spec.chunk))[:, None] / ts[None, :]
    want = np.concatenate([np.cos(rad), np.sin(rad)], axis=1).astype(np.float32)
    assert np.allclose(srope, want, atol=1e-6)
    # the mask tiles: the query groups' and key blocks' counts
    mc, nb = CFG.MCOLS, -(-im.cap // 256)
    assert im.io["mask"] + mc * nb * CFG.MCOLS * 257 * 4 <= im.io["smask"]
    assert L == 2 * 4 + spec.lang_len and int(pad.sum()) == L - 2   # (the padded tokens)


# ---- the real-sized stack ----------------------------------------------------------------

REAL = dict(hidden=2048, expert_hidden=1024, intermediate=16384, expert_intermediate=4096,
            heads=8, kv_heads=1, head=256, layers=18, expert_layers=18, eps=1e-6, chunk=50,
            steps=10, action_dim=32, state_dim=32, lang_len=200, images=3, image_tokens=256,
            min_period=0.004, max_period=4.0)


class _Shaped:
    """A weight's shape without its data (the Image's placement reads no more)."""

    def __init__(self, shape):
        self.shape = shape


class _Shapes(dict):
    def items(self):
        return [(k, _Shaped(v)) for k, v in super().items()]


def real_text_weights(spec):
    """The text stack's tensors' shapes (the Image's placement and the kernels' views)."""
    W = {}
    for i in range(spec.layers):
        p = f"paligemma.model.language_model.layers.{i}."
        W[p + "input_layernorm.weight"] = (spec.hidden,)
        W[p + "post_attention_layernorm.weight"] = (spec.hidden,)
        W[p + "self_attn.q_proj.weight"] = (spec.heads * spec.head, spec.hidden)
        W[p + "self_attn.k_proj.weight"] = (spec.kv_heads * spec.head, spec.hidden)
        W[p + "self_attn.v_proj.weight"] = (spec.kv_heads * spec.head, spec.hidden)
        W[p + "self_attn.o_proj.weight"] = (spec.hidden, spec.heads * spec.head)
        W[p + "mlp.gate_proj.weight"] = (spec.intermediate, spec.hidden)
        W[p + "mlp.up_proj.weight"] = (spec.intermediate, spec.hidden)
        W[p + "mlp.down_proj.weight"] = (spec.hidden, spec.intermediate)
    W["paligemma.model.language_model.norm.weight"] = (spec.hidden,)
    return _Shapes(W)


def test_the_real_sized_stack_s_programs_fit_the_card():
    """The π0.5 policy's text stack (hidden 2048, 8 heads over one KV head of 256, 18 layers,
    a 968-row prefix: 3 cameras x 256 tokens + 200 language) compiles for the card: every
    layer's K/V and layer programs trace, and the run's order is layer by layer."""
    import dataclasses
    from opentpu.isasim import board_config
    spec = Spec(**REAL)
    cfg = dataclasses.replace(board_config(), MCOLS=8)
    im = Image(spec, cfg, real_text_weights(spec), vision=None, rows=968, npatch=256)
    L = 3 * 256 + spec.lang_len
    ts = TextStack(im)
    P, runs = ts.programs(L)
    assert len(P) == 2 * spec.layers and len(runs) == 2 * spec.layers
    assert [n for n, _ in runs][:4] == ["kv0", "a0", "kv1", "a1"]
    for name in P:                                  # (each one program a slice)
        progs, ra = P[name]
        assert len(progs) == 1 and len(progs[0]) > 0
    with pytest.raises(ValueError, match="exceed the image"):
        ts.check(969)
