"""π0.5's tower and projector on the card (Vision.encode: kernels/vit.py's phases on the
ISA simulator, int8 weights and operands, the LayerNorm biases folded) against the numpy
reference (VisionReference): every row's cosine >= 0.999, as SmolVLA's tower test. The real
SigLIP's programs (27 layers, 16 heads of 72, F 4304 row-padded to 4352) trace for the
card. No cached checkpoint needed."""
import dataclasses

import numpy as np
import pytest

from opentpu.isasim import Config, board_config
from opentpu.llm.qwen3 import IsaBackend
from opentpu.llm.pi05 import Image, Spec, Vision, VisionSpec
from test_pi05_image import CFG, TINY, tiny_weights

# a card-sized tiny tower: C 128 (2 heads of 64, padded to D on the card), F 128, 2 layers,
# a 32x32 image (256 patches: the KV scratch's V^T rows are cap apart, a D multiple)
VS = dict(hidden=128, heads=2, head=64, layers=2, intermediate=128, channels=3, patch=2,
          image_size=32, act="gelu_pytorch_tanh", ln_eps=1e-6, text_hidden=96)


def tower_weights(vs, spec, rng):
    """The tower's and the projector's tensors (the reference's names), random."""
    C, F_, P = vs.hidden, vs.intermediate, vs.patch
    W = {}

    def lin(n, o, i):
        W[n + ".weight"] = (rng.standard_normal((o, i)) / np.sqrt(i)).astype(np.float32)
        W[n + ".bias"] = (0.1 * rng.standard_normal(o)).astype(np.float32)

    def ln(n):
        W[n + ".weight"] = (1 + 0.1 * rng.standard_normal(C)).astype(np.float32)
        W[n + ".bias"] = (0.1 * rng.standard_normal(C)).astype(np.float32)

    k = "paligemma.model.vision_tower.vision_model.embeddings.patch_embedding."
    W[k + "weight"] = (rng.standard_normal((C, 3, P, P)) / 24).astype(np.float32)
    W[k + "bias"] = (0.1 * rng.standard_normal(C)).astype(np.float32)
    W["paligemma.model.vision_tower.vision_model.embeddings.position_embedding.weight"] = \
        (0.5 * rng.standard_normal(((vs.image_size // P) ** 2, C))).astype(np.float32)
    for i in range(vs.layers):
        p = "paligemma.model.vision_tower.vision_model.encoder.layers." + str(i) + "."
        ln(p + "layer_norm1")
        for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
            lin(p + "self_attn." + n, C, C)
        ln(p + "layer_norm2")
        lin(p + "mlp.fc1", F_, C)
        lin(p + "mlp.fc2", C, F_)
    ln("paligemma.model.vision_tower.vision_model.post_layernorm")
    W["paligemma.model.multi_modal_projector.linear.weight"] = \
        (rng.standard_normal((spec.hidden, C)) / np.sqrt(C)).astype(np.float32)
    W["paligemma.model.multi_modal_projector.linear.bias"] = \
        (0.1 * rng.standard_normal(spec.hidden)).astype(np.float32)
    return W


def image(W, vs, spec, npatch=256, cap=64, rows=16):
    im = Image(spec, CFG, W, cap=cap, vision=vs, rows=rows, npatch=npatch)
    return im, im.build(W)


@pytest.fixture(scope="module")
def tiny():
    rng = np.random.default_rng(0)
    vs = VisionSpec(**VS)
    spec = Spec(**TINY)
    w = tower_weights(vs, spec, rng)
    im, img = image(w, vs, spec)
    return vs, spec, w, im, IsaBackend(CFG, [img])


@pytest.mark.parametrize("size", [(4, 4), (2, 8)])
def test_the_tower_on_the_card_is_the_reference(tiny, size):
    """A crop of h x w patches through the card's tower and projector (Vision.encode: the
    vit phases, int8 weights and operands, the LN biases folded) gives VisionReference's
    rows (fp32) to within int8's error: every row's cosine >= 0.999."""
    from opentpu.llm.pi05 import VisionReference
    vs, spec, W, im, be = tiny
    h, w = size
    rng = np.random.default_rng(h * 100 + w)
    pv = rng.uniform(-1, 1, (1, 3, h * vs.patch, w * vs.patch)).astype(np.float32)
    # the patch rows in the window order (c, kh, kw), as the reference's embeddings lay them
    P = pv.reshape(1, 3, h, vs.patch, w, vs.patch).transpose(0, 2, 4, 1, 3, 5) \
        .reshape(1, h * w, 3 * vs.patch ** 2)[0]
    got = Vision(im).encode(be, P, (h, w))
    ref = VisionReference(vs, W).forward(pv)[0]
    assert got.shape == ref.shape == (h * w, spec.hidden)
    cos = (got * ref).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(ref, axis=-1)
    assert cos.min() >= 0.999, cos.min()
    assert np.abs(got - ref).max() < 0.05 * np.abs(ref).max()


def test_the_host_rows_are_the_reference_s_positions(tiny):
    """host_rows: the patch rows padded to the card's K, and the position table's rows in
    raster order (SigLIP's learned table, no bucketization)."""
    vs, spec, W, im, _be = tiny
    rng = np.random.default_rng(11)
    P = rng.uniform(-1, 1, (16, 12)).astype(np.float32)
    p, e = Vision(im).host_rows(P)
    assert p.shape == (16, im.kp) and np.array_equal(p[:, :12], P)
    assert not p[:, 12:].any()
    pos = W["paligemma.model.vision_tower.vision_model.embeddings.position_embedding.weight"]
    assert np.allclose(e, pos[:16], atol=1e-6)


# ---- the real SigLIP: the programs trace for the card --------------------------------

REAL_VISION = dict(hidden=1152, heads=16, head=72, layers=27, intermediate=4304, channels=3,
                   patch=14, image_size=224, act="gelu_pytorch_tanh", ln_eps=1e-6,
                   text_hidden=2048)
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


def real_weights(spec, vs):
    """The real π0.5's tensors' shapes (the Image's placement and the kernels' views)."""
    W = {}

    def lin(n, o, i):
        W[n + ".weight"] = (o, i)
        W[n + ".bias"] = (o,)

    for i in range(spec.layers):
        p = "paligemma.model.language_model.layers." + str(i) + "."
        W[p + "input_layernorm.weight"] = (spec.hidden,)
        W[p + "post_attention_layernorm.weight"] = (spec.hidden,)
        lin(p + "self_attn.q_proj", spec.heads * spec.head, spec.hidden)
        lin(p + "self_attn.k_proj", spec.kv_heads * spec.head, spec.hidden)
        lin(p + "self_attn.v_proj", spec.kv_heads * spec.head, spec.hidden)
        lin(p + "self_attn.o_proj", spec.hidden, spec.heads * spec.head)
        lin(p + "mlp.gate_proj", spec.intermediate, spec.hidden)
        lin(p + "mlp.up_proj", spec.intermediate, spec.hidden)
        lin(p + "mlp.down_proj", spec.hidden, spec.intermediate)
    W["paligemma.model.language_model.norm.weight"] = (spec.hidden,)
    W["paligemma.lm_head.weight"] = (257152, spec.hidden)
    for i in range(spec.expert_layers):
        p = "gemma_expert.model.layers." + str(i) + "."
        lin(p + "input_layernorm.dense", 3 * spec.expert_hidden, spec.expert_hidden)
        lin(p + "post_attention_layernorm.dense", 3 * spec.expert_hidden, spec.expert_hidden)
        lin(p + "self_attn.q_proj", spec.heads * spec.head, spec.expert_hidden)
        lin(p + "self_attn.k_proj", spec.kv_heads * spec.head, spec.expert_hidden)
        lin(p + "self_attn.v_proj", spec.kv_heads * spec.head, spec.expert_hidden)
        lin(p + "self_attn.o_proj", spec.expert_hidden, spec.heads * spec.head)
        lin(p + "mlp.gate_proj", spec.expert_intermediate, spec.expert_hidden)
        lin(p + "mlp.up_proj", spec.expert_intermediate, spec.expert_hidden)
        lin(p + "mlp.down_proj", spec.expert_hidden, spec.expert_intermediate)
    lin("gemma_expert.model.norm.dense", 3 * spec.expert_hidden, spec.expert_hidden)
    lin("action_in_proj", spec.expert_hidden, spec.action_dim)
    lin("action_out_proj", spec.action_dim, spec.expert_hidden)
    lin("time_mlp_in", spec.expert_hidden, spec.expert_hidden)
    lin("time_mlp_out", spec.expert_hidden, spec.expert_hidden)
    C, F_, P = vs.hidden, vs.intermediate, vs.patch
    W["paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight"] = \
        (C, 3, P, P)
    W["paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.bias"] = (C,)
    W["paligemma.model.vision_tower.vision_model.embeddings.position_embedding.weight"] = \
        ((vs.image_size // P) ** 2, C)
    for i in range(vs.layers):
        p = "paligemma.model.vision_tower.vision_model.encoder.layers." + str(i) + "."
        for n in ("layer_norm1", "layer_norm2"):
            W[p + n + ".weight"], W[p + n + ".bias"] = (C,), (C,)
        for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
            lin(p + "self_attn." + n, C, C)
        lin(p + "mlp.fc1", F_, C)
        lin(p + "mlp.fc2", C, F_)
    W["paligemma.model.vision_tower.vision_model.post_layernorm.weight"] = (C,)
    W["paligemma.model.vision_tower.vision_model.post_layernorm.bias"] = (C,)
    lin("paligemma.model.multi_modal_projector.linear", spec.hidden, C)
    return _Shapes(W)


@pytest.fixture(scope="module")
def real():
    spec, vs = Spec(**REAL), VisionSpec(**REAL_VISION)
    cfg = dataclasses.replace(board_config(), MCOLS=8)   # (the 8:1 GQA needs the m8 MXU)
    im = Image(spec, cfg, real_weights(spec, vs), vision=vs, npatch=256)
    return spec, vs, im


def test_the_real_sized_towers_programs_fit_the_card(real):
    """The π0.5 policy's tower (SigLIP-So400m: C 1152, 16 heads of 72 padded to 128, F 4304
    row-padded to 4352, 27 layers, a 224x224 image: 256 patches) and its projector compile
    for the card: every phase's program traces (the same sizes the real checkpoint's)."""
    spec, vs, im = real
    assert im.tF == 4352 and im.kp == 640          # (the plan's paddings)
    v = Vision(im)
    P, runs = v.programs(256)
    assert len(P) == 2 + 3 * vs.layers and len(runs) == 2 + 3 * vs.layers
    assert [n for n, _ in runs][:4] == ["embed", "q0", "a0", "o0"]
    for name in P:                                  # (each one program a slice)
        progs, ra = P[name]
        assert len(progs) == 1 and len(progs[0]) > 0
    with pytest.raises(ValueError, match="work area holds"):
        v.encode(None, np.zeros((257, 588), np.float32), (17, 16))
