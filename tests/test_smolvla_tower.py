"""SmolVLA's tower and connector on the card (Vision.encode: kernels/vit.py's phases on the
ISA simulator, int8 weights and operands) against the numpy reference (VisionReference):
every row's cosine >= 0.999, as MiniCPM-V's tower test. The real-sized tower's programs
trace (fit) for the card. No cached checkpoint needed."""
import numpy as np
import pytest

from opentpu.isasim import board_config, Config
from opentpu.llm.qwen3 import IsaBackend, _Bump
from opentpu.llm.smolvla import Image, Spec, Vision, VisionSpec

# a card-sized tiny tower: C 128 (2 heads of 64, padded to D on the card), F 128, 2 layers,
# a 32x32 image (256 patches: the KV scratch's V^T rows are cap apart, a D multiple), the
# connector's scale 2 (64 tokens of 512)
VS = dict(hidden=128, heads=2, head=64, layers=2, intermediate=128, channels=3, patch=2,
          image_size=32, act="gelu_pytorch_tanh", ln_eps=1e-6, scale=2)
# the policy's spec (the connector's output width and the image's areas)
SPEC = dict(hidden=96, expert_hidden=72, intermediate=256, expert_intermediate=256,
            heads=6, kv_heads=2, head=16, layers=4, expert_layers=4, eps=1e-5, chunk=6,
            steps=8, state_dim=8, action_dim=4, lang_len=5, min_period=0.004, max_period=4.0,
            attention_bias=False, mlp_bias=False, attention_mode="cross_attn",
            self_attn_every_n=2)
CFG = Config(S=1, D=128, MCOLS=4, ACT_BLOCKS=128, DRAM_BYTES=1 << 26)


def tower_weights(vs, spec, rng):
    """The tower's and the connector's tensors (the reference's names), random."""
    C, F, P = vs.hidden, vs.intermediate, vs.patch
    W = {}

    def lin(n, o, i):
        W[n + ".weight"] = (rng.standard_normal((o, i)) / np.sqrt(i)).astype(np.float32)
        W[n + ".bias"] = (0.1 * rng.standard_normal(o)).astype(np.float32)

    def ln(n):
        W[n + ".weight"] = (1 + 0.1 * rng.standard_normal(C)).astype(np.float32)
        W[n + ".bias"] = (0.1 * rng.standard_normal(C)).astype(np.float32)

    k = f"vlm.model.vision_model.embeddings.patch_embedding."
    W[k + "weight"] = (rng.standard_normal((C, 3, P, P)) / 24).astype(np.float32)
    W[k + "bias"] = (0.1 * rng.standard_normal(C)).astype(np.float32)
    W["vlm.model.vision_model.embeddings.position_embedding.weight"] = \
        (0.5 * rng.standard_normal(((vs.image_size // P) ** 2, C))).astype(np.float32)
    for i in range(vs.layers):
        p = f"vlm.model.vision_model.encoder.layers.{i}."
        ln(p + "layer_norm1")
        for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
            lin(p + "self_attn." + n, C, C)
        ln(p + "layer_norm2")
        lin(p + "mlp.fc1", F, C)
        lin(p + "mlp.fc2", C, F)
    ln("vlm.model.vision_model.post_layernorm")
    W["vlm.model.connector.modality_projection.proj.weight"] = \
        (rng.standard_normal((spec.hidden, C * vs.scale ** 2)) / np.sqrt(C)).astype(np.float32)
    return W


def image(W, vs, spec, npatch=256, cap=16, rows=16):
    im = Image(spec, CFG, W, cap=cap, vision=vs, rows=rows, npatch=npatch)
    return im, im.build(W)


@pytest.fixture(scope="module")
def tiny():
    rng = np.random.default_rng(0)
    vs = VisionSpec(**VS)
    spec = Spec(**SPEC)
    W = tower_weights(vs, spec, rng)
    im, img = image(W, vs, spec)
    return vs, spec, W, im, IsaBackend(CFG, [img])


@pytest.mark.parametrize("size", [(4, 4), (2, 8)])
def test_the_tower_on_the_card_is_the_reference(tiny, size):
    """A crop of h x w patches through the card's tower and connector (Vision.encode: the
    vit phases, int8 weights and operands, the LN biases folded) gives VisionReference's
    rows (fp32) to within int8's error: every row's cosine >= 0.999."""
    from opentpu.llm.smolvla import VisionReference
    vs, spec, W, im, be = tiny
    h, w = size
    rng = np.random.default_rng(h * 100 + w)
    pv = rng.uniform(-1, 1, (1, 3, h * vs.patch, w * vs.patch)).astype(np.float32)
    # the patch rows in the window order (c, kh, kw), as the reference's embeddings lay them
    P = pv.reshape(1, 3, h, vs.patch, w, vs.patch).transpose(0, 2, 4, 1, 3, 5) \
        .reshape(1, h * w, 3 * vs.patch ** 2)[0]
    got = Vision(im).encode(be, P, (h, w))
    ref = VisionReference(vs, W).forward(pv)[0]
    assert got.shape == ref.shape == (h * w // vs.scale ** 2, spec.hidden)
    cos = (got * ref).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(ref, axis=-1)
    assert cos.min() >= 0.999, cos.min()
    assert np.abs(got - ref).max() < 0.05 * np.abs(ref).max()


def test_the_host_rows_are_the_reference_s_positions(tiny):
    """host_rows: the patch rows padded to the card's K, and the position table's rows at
    the reference's bucketized ids (a full grid's fractions i / n bucketize right: raster)."""
    vs, spec, W, im, _be = tiny
    rng = np.random.default_rng(11)
    P = rng.uniform(-1, 1, (16, 12)).astype(np.float32)
    p, e = Vision(im).host_rows(P, (4, 4))
    assert p.shape == (16, im.kp) and np.array_equal(p[:, :12], P)
    assert not p[:, 12:].any()
    pos = W["vlm.model.vision_model.embeddings.position_embedding.weight"]
    n_side = vs.image_size // vs.patch          # 16: the full grid's ids are raster
    want = pos[(np.arange(4)[:, None] * 4 * n_side + np.arange(4)[None, :] * 4).reshape(-1)]
    assert np.allclose(e, want, atol=1e-6)


def test_the_real_sized_towers_programs_fit_the_card():
    """The bicmol policy's tower (C 768, 12 heads of 64, F 3072, 12 layers, a 512x512
    image: 1024 patches) and its connector compile for the card: every phase's program
    traces (the same sizes the real checkpoint's)."""
    vs = VisionSpec(hidden=768, heads=12, head=64, layers=12, intermediate=3072, channels=3,
                    patch=16, image_size=512, act="gelu_pytorch_tanh", ln_eps=1e-6, scale=4)
    spec = Spec(hidden=960, expert_hidden=720, intermediate=2560, expert_intermediate=2048,
                heads=15, kv_heads=5, head=64, layers=16, expert_layers=16, eps=1e-5, chunk=50,
                steps=10, state_dim=32, action_dim=32, lang_len=48, min_period=0.004,
                max_period=4.0, attention_bias=False, mlp_bias=False,
                attention_mode="cross_attn", self_attn_every_n=2)
    rng = np.random.default_rng(0)
    W = tower_weights(vs, spec, rng)
    im = Image(spec, board_config(), W, cap=512, vision=vs, rows=256, npatch=1024)
    vi = Vision(im)
    P_, runs = vi.programs(1024)
    assert len(P_) == 2 + 3 * vs.layers          # embed, 12 x (qkv, attend, out), project
    assert [n for n, _ in runs][:4] == ["embed", "q0", "a0", "o0"]
    assert "project" not in dict(runs)           # (the shuffle's rows are written first)
