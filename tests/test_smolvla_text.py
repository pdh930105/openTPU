"""The text stack's prefix run on the card (TextStack: prefix_kv + prefix_layer per layer on
the ISA simulator, int8 weights and operands) against the numpy reference (Reference.prefix):
each layer's K/V cache rows, which are what the expert reads -- every line the layers before
it wrote. The last layer's MLP output is not this stage's (the reference's final norm and the
LM head are the policy's), so it is the cache that is checked. The real-sized stack's 32
programs trace for the card. No cached checkpoint needed."""
import numpy as np
import pytest

from opentpu.isasim import Config
from opentpu.llm.qwen3 import IsaBackend
from opentpu.llm.smolvla import (Image, Prefix, Reference, Spec, TextStack, VisionSpec,
                                 k_scale_bytes)
from test_smolvla_image import CFG, TINY, VTINY, tiny_weights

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
    state = rng.normal(size=(1, spec.state_dim)).astype(np.float32)
    imgs = [rng.normal(size=(1, 4, spec.hidden)).astype(np.float32) for _ in range(2)]
    L, pad, att, pos = Prefix(im).compose(be, w, lang, lpad, state, imgs)
    TextStack(im).run(be, L)
    ref = Reference(spec, w)
    embs, rpad, ratt = ref.embed_prefix(lang, lpad, state, images=imgs)
    cache, _ = ref.prefix(embs, rpad, ratt)
    return spec, im, be, cache, L, pad


def cache_rows(im, be, li, L):
    """The card's cache of layer li as (K, V) [kv_heads, L, head], dequantized: K's token-major
    int8 rows (an fp32 scale a token at d = D), V^T's int8 columns (a scale a token)."""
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
    error: every row the experts read (the pads hold) at cosine >= 0.999, and within a few
    percent of the cache's scale.

    A padded row is the exception, and unread: its query's keys are all masked, so the
    reference's float32 softmax over all-BIG_NEG scores is uniform over the cache while the
    card's has no key at all to average -- and the row is masked out of every other query's
    attention and of the expert's cross-attention (the pads), so nothing reads it."""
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


REAL = dict(hidden=960, expert_hidden=720, intermediate=2560, expert_intermediate=2048,
            heads=15, kv_heads=5, head=64, layers=16, expert_layers=16, eps=1e-5, chunk=50,
            steps=10, state_dim=32, action_dim=32, lang_len=48, min_period=0.004,
            max_period=4.0, attention_bias=False, mlp_bias=False,
            attention_mode="cross_attn", self_attn_every_n=2)
REAL_VISION = dict(hidden=768, heads=12, head=64, layers=12, intermediate=3072, channels=3,
                   patch=16, image_size=512, act="gelu_pytorch_tanh", ln_eps=1e-6, scale=4)


class _Shaped:
    """A weight's shape without its data (the Image's placement reads no more)."""

    def __init__(self, shape):
        self.shape = shape


class _Shapes(dict):
    def items(self):
        return [(k, _Shaped(v)) for k, v in super().items()]


def real_weights(spec):
    """The text stack's tensors' shapes (the Image's placement and the kernels' views)."""
    W = {}
    for i in range(spec.layers):
        p = f"vlm.model.text_model.layers.{i}."
        W[p + "input_layernorm.weight"] = (spec.hidden,)
        W[p + "post_attention_layernorm.weight"] = (spec.hidden,)
        W[p + "self_attn.q_proj.weight"] = (spec.heads * spec.head, spec.hidden)
        W[p + "self_attn.k_proj.weight"] = (spec.kv_heads * spec.head, spec.hidden)
        W[p + "self_attn.v_proj.weight"] = (spec.kv_heads * spec.head, spec.hidden)
        W[p + "self_attn.o_proj.weight"] = (spec.hidden, spec.heads * spec.head)
        W[p + "mlp.gate_proj.weight"] = (spec.intermediate, spec.hidden)
        W[p + "mlp.up_proj.weight"] = (spec.intermediate, spec.hidden)
        W[p + "mlp.down_proj.weight"] = (spec.hidden, spec.intermediate)
    return _Shapes(W)


def test_the_real_sized_stack_s_programs_fit_the_card():
    """The bicmol policy's text stack (hidden 960, 15 heads / 5 KV of 64, 16 layers, a 177-row
    prefix: 2 cameras x 64 tokens + 48 language + 1 state) compiles for the card: every
    layer's K/V and layer programs trace, and the run's order is layer by layer."""
    from opentpu.isasim import board_config
    spec, vs = Spec(**REAL), VisionSpec(**REAL_VISION)
    cfg = board_config()
    im = Image(spec, cfg, real_weights(spec), cap=512, vision=vs, rows=256, npatch=1024)
    L = 2 * 64 + spec.lang_len + 1
    ts = TextStack(im)
    P, runs = ts.programs(L)
    assert len(P) == 2 * spec.layers and len(runs) == 2 * spec.layers
    assert [n for n, _ in runs][:4] == ["kv0", "a0", "kv1", "a1"]
    for name in P:                                  # (each one program a slice)
        progs, ra = P[name]
        assert len(progs) == 1 and len(progs[0]) > 0
    with pytest.raises(ValueError, match="exceed the image"):
        ts.check(257)
