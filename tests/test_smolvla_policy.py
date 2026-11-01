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


def test_the_camera_s_patch_rows_are_the_reference_s_window_order(tiny):
    """Policy.camera: a grid's raster order, each row its (c, kh, kw) window padded to the
    card's K (the reference's `embeddings`' transpose -- the window order a patch conv
    reads). The end-to-end test below is insensitive to a permutation (the flow dilutes
    it), so the rows are checked directly."""
    from opentpu.llm.smolvla import Policy, prepare_images
    spec, vs, w, im, be, pol, ref = tiny
    rng = np.random.default_rng(31)
    x = rng.integers(0, 256, (1, 3, 6, 10), dtype=np.uint8)
    P, size = pol.camera(x)
    pre = prepare_images([x], (8, 8))[0]
    hh, ww = size
    correct = pre.reshape(3, hh, vs.patch, ww, vs.patch).transpose(1, 3, 0, 2, 4) \
        .reshape(-1, 3 * vs.patch ** 2)
    assert P.shape == (hh * ww, correct.shape[1])
    assert np.array_equal(P, correct)


def test_the_engine_s_action_queue(tiny):
    """PolicyEngine.select_action: lerobot's queue -- `n_action_steps` of a chunk's head an
    observation, the chunk re-run only when the queue empties. Four observations, two actions
    a chunk: two chunks (the first two observations the first chunk's head, the third the
    second chunk's -- a new noise), the runs counted, the first chunk the reference's
    (the engine's seeded noise)."""
    from opentpu.llm.smolvla import PolicyEngine, VisionReference, prepare_images
    spec, vs, w, im, be, pol, ref = tiny
    eng = PolicyEngine(im, IsaBackend(CFG, [im.build(w)]), w, resize=(8, 8),
                       n_action_steps=2, seed=3)
    rng = np.random.default_rng(21)
    a = rng.integers(0, 256, (1, 3, 6, 10), dtype=np.uint8)
    b = rng.uniform(0, 1, (1, 3, 8, 8)).astype(np.float32)
    lang = rng.integers(1, 41, (1, spec.lang_len))
    lpad = np.ones((1, spec.lang_len), bool)
    lpad[:, -1] = False
    state = rng.normal(size=(1, spec.state_dim)).astype(np.float32)
    noise = np.random.default_rng(3).standard_normal((spec.chunk, spec.action_dim)) \
        .astype(np.float32)                    # (the engine's seeded first chunk's)
    pre = [prepare_images([a], (8, 8))[0], prepare_images([b], (8, 8))[0]]
    embs, pad, att = ref.embed_prefix(
        lang, lpad, state, images=[VisionReference(vs, w).forward(p[None]) for p in pre])
    want = ref.sample_actions(embs, pad, att, noise[None])[0]
    obs = (lang, lpad, state, [a, b])
    o1, o2 = eng.select_action(*obs), eng.select_action(*obs)
    for got, w_, name in ((o1, want[0], "1st"), (o2, want[1], "2nd")):
        assert np.allclose(got, w_, rtol=0.05, atol=0.05 * np.abs(w_).max()), name
    o3 = eng.select_action(*obs)               # (the queue empty: a new chunk, a new noise)
    assert not np.array_equal(o3, o1) and not np.array_equal(o3, want[2])
    eng.select_action(*obs)
    assert len(eng.runs) == 2 and eng.runs[0] > 0
    assert eng.runs[0] - eng.runs[1] == len(im.cross_layers)   # (the cross prep: once)
    assert len(eng.counting.stats) == sum(eng.runs) and eng.seconds > 0
    # the whole chunk (predict_action_chunk), the queue refilled
    eng2 = PolicyEngine(im, IsaBackend(CFG, [im.build(w)]), w, resize=(8, 8), seed=3)
    chunk = eng2.predict_action_chunk(*obs)
    assert chunk.shape == (spec.chunk, spec.action_dim)
    assert np.allclose(chunk, want, rtol=0.05, atol=0.05 * np.abs(want).max())
    assert eng2.select_action(*obs).shape == (spec.action_dim,)
    with pytest.raises(ValueError, match="n_action_steps"):
        PolicyEngine(im, be, w, resize=(8, 8), n_action_steps=0)


class _StartWait:
    """A board backend's shape (start + wait, its run taking no args): the engine's runs go
    through it, the programs started not run."""

    def __init__(self, be):
        self.be, self.starts = be, 0

    def write(self, s, addr, data):
        self.be.write(s, addr, data)

    def read(self, s, addr, n):
        return self.be.read(s, addr, n)

    def start(self, programs, args=None):
        self.starts += 1
        self.be.run(programs, args=args)

    def wait(self):
        return {}


def test_the_engine_runs_the_board_s_way(tiny):
    """The engine on a start+wait backend (the board's: its run takes no programs' args):
    every program started, the actions the ISA simulator's."""
    from opentpu.llm.smolvla import PolicyEngine
    spec, vs, w, im, be, pol, ref = tiny
    sb = _StartWait(IsaBackend(CFG, [im.build(w)]))
    eng = PolicyEngine(im, sb, w, resize=(8, 8), seed=3)
    rng = np.random.default_rng(21)
    a = rng.integers(0, 256, (1, 3, 6, 10), dtype=np.uint8)
    b = rng.uniform(0, 1, (1, 3, 8, 8)).astype(np.float32)
    lang = rng.integers(1, 41, (1, spec.lang_len))
    lpad = np.ones((1, spec.lang_len), bool)
    state = rng.normal(size=(1, spec.state_dim)).astype(np.float32)
    got = eng.predict_action_chunk(lang, lpad, state, [a, b])
    assert got.shape == (spec.chunk, spec.action_dim)
    assert sb.starts == sum(eng.runs) > 0                 # (every program started)
    be2 = IsaBackend(CFG, [im.build(w)])
    want = PolicyEngine(im, be2, w, resize=(8, 8), seed=3).predict_action_chunk(
        lang, lpad, state, [a, b])
    assert np.array_equal(got, want)                      # (the same programs, the same bits)
