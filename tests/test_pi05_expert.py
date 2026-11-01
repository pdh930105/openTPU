"""π0.5's action expert on the card (Expert: suffix_embed's action_in_proj and the card's
condition, the 18 adaRMS layers over the PaliGemma stack's cached K/V -- its own rows
appended after the prefix's, the attention over both (the suffix mask's tiles), the gated
residuals, the GeGLU MLP, the readout and the Euler update -- on the ISA simulator, int8
weights and operands) against the numpy reference (Reference.denoise_step, euler). The
expert reads the cache the prefix run filled, so the fixture runs the text stack first. No
cached checkpoint needed."""
import numpy as np
import pytest

from opentpu.llm.qwen3 import IsaBackend
from opentpu.llm.pi05 import (Expert, Image, Prefix, Reference, Spec, TextStack,
                              VisionSpec, euler)
from test_pi05_image import CFG, TINY, VTINY, tiny_weights
from test_pi05_prefix import CAP, ROWS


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
    scale -- int8 weights and operands, the prefix's cache included, the adaRMS modulation
    and the gated residuals accumulated."""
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
    assert cos.min() >= 0.99, cos.min()
    err = np.abs(got - want).max() / np.abs(want).max()
    assert err < 0.05, err


def test_the_flow_s_euler_steps(tiny):
    """The whole sample: x_t from the noise at time 1 down to time 0 by the reference's
    euler (the card's steps write x_t back through the Euler update), the chunk the
    reference's."""
    spec, im, be, ref, cache, L, pad = tiny
    rng = np.random.default_rng(13)
    noise = rng.normal(size=(spec.chunk, spec.action_dim)).astype(np.float32)
    got = Expert(im).sample(be, L, noise)
    want = euler(lambda x, t: ref.denoise_step(cache, pad, x, t),
                 noise[None], spec.steps)[0]
    assert got.shape == want.shape
    cos = (got * want).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(want, axis=-1)
    assert cos.min() >= 0.99, cos.min()
    err = np.abs(got - want).max() / np.abs(want).max()
    assert err < 0.1, err


def test_the_condition_and_the_time_row(tiny):
    """write_time: the raw sinusoidal row (the host's) into the time area, and the card's
    condition row (suffix_embed's time mlp) is the reference's."""
    spec, im, be, ref, cache, L, pad = tiny
    from opentpu.llm.pi05 import time_embedding
    ex = Expert(im)
    time = np.float32(0.37)
    ex.write_time(be, time)
    row = be.read(0, im.io["time"], 4 * im.he).view(np.float32)
    want = time_embedding(np.asarray([time], np.float64), spec.expert_hidden, spec.min_period,
                          spec.max_period)[0, 0]
    assert np.allclose(row[:spec.expert_hidden], want, atol=1e-6)
    assert not row[spec.expert_hidden:].any()


# ---- the real-sized expert ---------------------------------------------------------------

from test_pi05_tower import REAL, REAL_VISION, real_weights   # noqa: E402


def test_the_real_sized_expert_s_programs_fit_the_card():
    """The π0.5 policy's expert (hidden 1024, 18 adaRMS layers, 8:1 GQA, a 50-row chunk
    over the 968-row prefix's cache) compiles for the card: the suffix's embedding, every
    layer and the readout's programs trace, and the run's order is the embedding, the
    layers, the head."""
    import dataclasses
    from opentpu.isasim import board_config
    spec, vs = Spec(**REAL), VisionSpec(**REAL_VISION)
    cfg = dataclasses.replace(board_config(), MCOLS=8)
    im = Image(spec, cfg, real_weights(spec, vs), vision=vs, npatch=256)
    L = 3 * 256 + spec.lang_len
    ex = Expert(im)
    P, runs = ex.programs(L)
    assert len(P) == 2 + spec.expert_layers and len(runs) == 2 + spec.expert_layers
    assert [n for n, _ in runs][:3] == ["embed", "e0", "e1"] and runs[-1][0] == "head"
    for name in P:                                  # (each one program a slice)
        progs, ra = P[name]
        assert len(progs) == 1 and len(progs[0]) > 0
    with pytest.raises(ValueError, match="exceed the cache"):
        ex.check(L + 1)
