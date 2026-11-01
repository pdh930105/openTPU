"""The action expert's denoising on the card (Expert: the suffix's embedding, its self and
cross layers, the cross layers' re-projected K/V and the readout on the ISA simulator, int8
weights and operands) against the numpy reference (Reference.denoise_step, sample_actions).
The expert reads the cache the prefix run filled, so the fixture runs the text stack first.
The last layer's MLP output is not read (the readout is the last norm's rows), and the padded
prefix rows are masked out of every attention. No cached checkpoint needed."""
import numpy as np
import pytest

from opentpu.llm.qwen3 import IsaBackend
from opentpu.llm.smolvla import Expert, Image, Prefix, Reference, TextStack
from test_smolvla_image import CFG, tiny_weights
from test_smolvla_text import CAP, ROWS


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
    Expert(im).prepare(be, L)
    ref = Reference(spec, w)
    embs, rpad, ratt = ref.embed_prefix(lang, lpad, state, images=imgs)
    cache, _ = ref.prefix(embs, rpad, ratt)
    return spec, im, be, ref, cache, L, rpad


def _write_x(im, x):
    """The flow's x into the image's x_t rows (the action columns, zeros to the padded
    width)."""
    xx = np.zeros((im.spec.chunk, im.ha), np.float32)
    xx[:, :im.spec.action_dim] = x
    return xx


def test_one_denoise_step_is_the_reference_s_velocity(tiny):
    """One step's v_t (the readout before the Euler update) is the reference's
    denoise_step's: every action row at cosine >= 0.99, within a few percent of the row's
    scale -- int8 weights and operands, the prefix's cache included."""
    spec, im, be, ref, cache, L, pad = tiny
    rng = np.random.default_rng(11)
    x = rng.normal(size=(spec.chunk, spec.action_dim)).astype(np.float32)
    time = np.float32(0.7)
    be.write(0, im.io["x_t"], _write_x(im, x))
    Expert(im).denoise(be, L, time)
    got = be.read(0, im.io["act"], 4 * spec.chunk * spec.action_dim).view(np.float32)
    got = got.reshape(spec.chunk, spec.action_dim)
    want = ref.denoise_step(cache, pad, x[None], np.asarray([time], np.float32))[0]
    assert got.shape == want.shape
    cos = (got * want).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(want, axis=-1)
    assert cos.min() >= 0.999, cos.min()
    assert np.abs(got - want).max() < 0.05 * np.abs(want).max()


def test_the_euler_loop_is_the_reference_s_sample_actions(tiny):
    """`sample`: 8 Euler steps of dt = -1/8 from the noise at time 1 to the chunk at time 0
    (the fixture's steps), every action row of the final chunk at cosine >= 0.99 and within a
    tenth of the chunk's scale of `Reference.sample_actions`."""
    spec, im, be, ref, cache, L, pad = tiny
    rng = np.random.default_rng(13)
    noise = rng.normal(size=(spec.chunk, spec.action_dim)).astype(np.float32)
    got = Expert(im).sample(be, L, noise)
    want = _reference_sample(ref, cache, pad, noise)
    assert got.shape == want.shape == (spec.chunk, spec.action_dim)
    cos = (got * want).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(want, axis=-1)
    assert cos.min() >= 0.999, cos.min()
    assert np.abs(got - want).max() < 0.02 * np.abs(want).max()


def _reference_sample(ref, cache, pad, noise):
    """Reference.sample_actions over a cache already filled (the prefix's run, fp32), which
    is what the fixture's reference cache is."""
    from opentpu.llm.smolvla import euler
    return euler(lambda x, t: ref.denoise_step(cache, pad, x, t), noise[None], ref.spec.steps)[0]


def real_expert_weights(spec):
    """The expert's and the wrapper's tensors' shapes (the Image's placement, no data)."""
    from test_smolvla_text import _Shapes
    W, kvw = {}, spec.kv_heads * spec.head
    for e in range(spec.expert_layers):
        p = f"vlm_with_expert.lm_expert.layers.{e}."
        W[p + "input_layernorm.weight"] = (spec.expert_hidden,)
        W[p + "post_attention_layernorm.weight"] = (spec.expert_hidden,)
        W[p + "self_attn.q_proj.weight"] = (spec.heads * spec.head, spec.expert_hidden)
        cross = not spec.self_attends(e * spec.multiple_of)
        W[p + "self_attn.k_proj.weight"] = (kvw, kvw if cross else spec.expert_hidden)
        W[p + "self_attn.v_proj.weight"] = (kvw, kvw if cross else spec.expert_hidden)
        W[p + "self_attn.o_proj.weight"] = (spec.expert_hidden, spec.heads * spec.head)
        W[p + "mlp.gate_proj.weight"] = (spec.expert_intermediate, spec.expert_hidden)
        W[p + "mlp.up_proj.weight"] = (spec.expert_intermediate, spec.expert_hidden)
        W[p + "mlp.down_proj.weight"] = (spec.expert_hidden, spec.expert_intermediate)
    W["vlm_with_expert.lm_expert.norm.weight"] = (spec.expert_hidden,)
    for n, shape in (("action_in_proj.weight", (spec.expert_hidden, spec.action_dim)),
                     ("action_in_proj.bias", (spec.expert_hidden,)),
                     ("action_out_proj.weight", (spec.action_dim, spec.expert_hidden)),
                     ("action_out_proj.bias", (spec.action_dim,)),
                     ("action_time_mlp_in.weight", (spec.expert_hidden, 2 * spec.expert_hidden)),
                     ("action_time_mlp_in.bias", (spec.expert_hidden,)),
                     ("action_time_mlp_out.weight", (spec.expert_hidden, spec.expert_hidden)),
                     ("action_time_mlp_out.bias", (spec.expert_hidden,))):
        W[n] = shape
    return _Shapes(W)


def test_the_real_sized_expert_s_programs_fit_the_card():
    """The bicmol policy's expert (720 wide, 15 heads / 5 KV of 64, 16 layers, a 50-row
    chunk) and its 8 cross layers trace for the card: the suffix's embedding, every layer,
    the readout and each cross layer's re-projected K/V."""
    from opentpu.isasim import board_config
    from opentpu.llm.smolvla import Spec, VisionSpec
    from test_smolvla_text import REAL, REAL_VISION
    spec, vs = Spec(**REAL), VisionSpec(**REAL_VISION)
    im = Image(spec, board_config(), real_expert_weights(spec), cap=512, vision=vs, rows=256,
               npatch=1024)
    ex, L = Expert(im), 2 * 64 + spec.lang_len + 1
    P, runs = ex.programs(L)
    assert len(P) == spec.layers + 2 and runs[0] == "embed" and runs[-1] == "head"
    assert len(im.cross_layers) == 8
    for name in P:
        progs, ra = P[name]
        assert len(progs) == 1 and len(progs[0]) > 0
    with pytest.raises(ValueError, match="exceed the"):
        ex.check(512)
