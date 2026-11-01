"""The whole policy on the card (Policy: the host's preprocessing, the tower and connector
per camera, the prefix's composition and text stack, the expert's cross layers and the
flow's Euler steps) against the numpy reference (Reference.sample_actions over
VisionReference's rows) on the ISA simulator, int8 weights and operands.

The tower is the card-sized tiny one (tests/test_smolvla_tower.py's VS, its hidden a whole
D block); the text, expert and head weights are the handmade tiny policy's. No cached
checkpoint needed."""
import numpy as np
import pytest

from opentpu.llm.qwen3 import IsaBackend
from opentpu.llm.smolvla import Image, Policy, Reference, Spec, VisionSpec
from test_smolvla_image import CFG, tiny_weights
from test_smolvla_tower import SPEC, VS, tower_weights
from test_smolvla_text import CAP, ROWS


@pytest.fixture(scope="module")
def tiny():
    spec, _vt, w = tiny_weights()
    assert isinstance(spec, Spec) and spec.hidden == SPEC["hidden"]
    vs = VisionSpec(**VS)
    w.update({k: np.asarray(a, np.float32) for k, a in tower_weights(vs, spec,
                                                                     np.random.default_rng(0))
              .items() if "vision_model" in k or "connector" in k})
    im = Image(spec, CFG, w, cap=CAP, vision=vs, rows=ROWS, npatch=128)
    be = IsaBackend(CFG, [im.build(w)])
    pol = Policy(im, be, w, resize=(8, 8))
    return spec, vs, w, im, be, pol, Reference(spec, w)


def test_the_policy_s_chunk_is_the_reference_s(tiny):
    """One observation through the whole card pipeline (two cameras, one a non-square uint8
    crop through resize_with_pad, the other a square fp32 one) gives the reference's
    `sample_actions` chunk: every action row at cosine >= 0.99, within a fifth of its
    scale -- the int8 error of the tower, the text stack and the expert accumulated."""
    from opentpu.llm.smolvla import prepare_images, resize_with_pad
    spec, vs, w, im, be, pol, ref = tiny
    from opentpu.llm.smolvla import VisionReference
    rng = np.random.default_rng(21)
    a = rng.integers(0, 256, (1, 3, 6, 10), dtype=np.uint8)       # (a non-square crop)
    b = rng.uniform(0, 1, (1, 3, 8, 8)).astype(np.float32)
    pre = [prepare_images([a], (8, 8))[0], prepare_images([b], (8, 8))[0]]
    lang = rng.integers(1, 41, (1, spec.lang_len))
    lpad = np.ones((1, spec.lang_len), bool)
    lpad[:, -1] = False                        # the padded language tokens
    state = rng.normal(size=(1, spec.state_dim)).astype(np.float32)
    noise = rng.normal(size=(spec.chunk, spec.action_dim)).astype(np.float32)
    got = pol.actions(lang, lpad, state, [a, b], noise=noise)
    embs, pad, att = ref.embed_prefix(
        lang, lpad, state, images=[VisionReference(vs, w).forward(p[None]) for p in pre])
    want = ref.sample_actions(embs, pad, att, noise[None])[0]
    assert got.shape == want.shape == (spec.chunk, spec.action_dim)
    cos = (got * want).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(want, axis=-1)
    assert cos.min() >= 0.999, cos.min()
    assert np.abs(got - want).max() < 0.05 * np.abs(want).max()
    # the preprocessing: both cameras resized to the grid the tiny tower takes
    assert pre[0].shape == pre[1].shape == (3, 8, 8)
    assert pre[1].min() >= -1.0 and pre[1].max() <= 1.0


def test_the_preprocessing_s_conventions(tiny):
    """resize_with_pad's and prepare_images' conventions (their values against lerobot's
    torch ones are the oracle's, tools/smolvla_hf.py): a square stays, a wide crop is
    resized and padded LEFT and TOP with 0 -- which the [-1, 1] scale turns into -1."""
    from opentpu.llm.smolvla import prepare_images, resize_with_pad
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 1, (3, 8, 8)).astype(np.float32)
    assert np.array_equal(resize_with_pad(x, 8, 8), x)
    wide = rng.uniform(0, 1, (3, 6, 10)).astype(np.float32)
    r = resize_with_pad(wide, 8, 8)
    assert r.shape == (3, 8, 8)
    assert not r[:, :4, :].any()                              # (the top's padding)
    assert r[:, 4:, :].tolist() != wide[:, :4, :].tolist()    # (resized: 6 -> 4 rows)
    p = prepare_images([wide[None]], (8, 8))[0]
    assert p.shape == (3, 8, 8)
    assert np.array_equal(p[:, :4, :], -np.ones((3, 4, 8), np.float32))
    u = rng.integers(0, 256, (1, 3, 8, 8), dtype=np.uint8)
    assert np.array_equal(prepare_images([u], (8, 8))[0],
                          u[0].astype(np.float32) / 255.0 * 2 - 1)
