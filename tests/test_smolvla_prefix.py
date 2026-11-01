"""The host's prefix composition (Prefix.compose): the prefix rows, pads, kinds, positions,
RoPE rows and the additive mask tiles, against the numpy reference (Reference.embed_prefix,
make_att_2d_masks). No card run -- the text stack's kernel is the next step -- the writes
go to a fake backend's memory."""
import numpy as np
import pytest

from opentpu.llm.smolvla import Image, Prefix, Reference, Spec, VisionSpec, make_att_2d_masks
from test_smolvla_image import CFG, tiny_weights

ATTN_BLOCK = 256


class _Fake:
    """A backend's write: the areas by address."""

    def __init__(self):
        self.mem = {}

    def write(self, s, addr, data):
        assert s == 0
        self.mem[addr] = np.ascontiguousarray(data)


@pytest.fixture(scope="module")
def pre():
    spec, v, w = tiny_weights()
    w = {k: np.asarray(a, np.float32) for k, a in w.items()}   # (the real loader's fp32)
    im = Image(spec, CFG, w, cap=16, vision=v, rows=16, npatch=16)
    return spec, v, w, im, _Fake()


def test_compose_is_the_reference_s_embed_prefix(pre):
    spec, v, w, im, be = pre
    rng = np.random.default_rng(3)
    lang = rng.integers(1, 41, (1, spec.lang_len))
    lpad = np.ones((1, spec.lang_len), bool)
    lpad[:, -2:] = False                       # the padded language tokens
    state = rng.normal(size=(1, spec.state_dim)).astype(np.float32)
    imgs = [rng.normal(size=(1, 4, spec.hidden)).astype(np.float32) for _ in range(2)]
    L, pad, att, pos = Prefix(im).compose(be, w, lang, lpad, state, imgs)
    ref = Reference(spec, w)
    embs, rpad, ratt = ref.embed_prefix(lang, lpad, state, images=imgs)
    assert L == embs.shape[1] == 4 + 4 + spec.lang_len + 1
    got = be.mem[im.io["prefix"]].reshape(L, im.hp)
    assert np.array_equal(got[:, :spec.hidden], embs[0])   # the images' rows scaled too
    assert not got[:, spec.hidden:].any()      # (the K padding's columns are zero)
    assert np.array_equal(pad, rpad[0]) and np.array_equal(att, ratt)
    assert np.array_equal(pos, np.cumsum(rpad[0].astype(np.int64)) - 1)


def test_compose_s_rope_and_mask_tiles(pre):
    spec, v, w, im, be = pre
    rng = np.random.default_rng(5)
    lang = rng.integers(1, 41, (1, spec.lang_len))
    lpad = np.ones((1, spec.lang_len), bool)
    lpad[:, -2:] = False                       # the padded language tokens
    state = rng.normal(size=(1, spec.state_dim)).astype(np.float32)
    imgs = [rng.normal(size=(1, 4, spec.hidden)).astype(np.float32)]
    L, pad, att, pos = Prefix(im).compose(be, w, lang, lpad, state, imgs)
    # the RoPE rows: lerobot's pairs, wavelength 10000, cos then sin
    rope = be.mem[im.io["rope"]].reshape(L, spec.head)
    d2 = spec.head // 2
    timescale = 10000.0 ** ((2.0 / spec.head) * np.arange(d2))
    for i in range(L):
        rad = pos[i] / timescale
        assert np.allclose(rope[i, :d2], np.cos(rad), atol=1e-6)
        assert np.allclose(rope[i, d2:], np.sin(rad), atol=1e-6)
    # the additive mask tiles: the query groups of MCOLS rows x the key blocks, -0 where
    # the key counts, -inf where not (the reference's 2-D mask)
    m2 = make_att_2d_masks(pad[None], att[None])[0]
    mc = CFG.MCOLS
    nb, ng = -(-im.cap // ATTN_BLOCK), -(-im.rows // mc)
    tiles = be.mem[im.io["mask"]].reshape(ng, nb, mc, ATTN_BLOCK + 1)
    assert tiles.shape == (ng, nb, mc, ATTN_BLOCK + 1)
    for g in range(ng):
        for b in range(nb):
            for r in range(mc):
                i = g * mc + r
                lo, hi = b * ATTN_BLOCK, min(L, (b + 1) * ATTN_BLOCK)
                if i < L and hi > lo:
                    assert np.array_equal(tiles[g, b, r, :hi - lo],
                                          np.where(m2[i, lo:hi], -0.0, -np.inf))
                rest = tiles[g, b, r, hi - lo if hi > lo else 0:ATTN_BLOCK]
                assert np.all(rest == -np.inf)             # the keys past the row count
            assert tiles[g, b, r, ATTN_BLOCK] == 0.0       # (the tile's pad word)
    # the kinds: the images' and the language's 0 (the state's 1); an image row sees no
    # state key and no padded language key, the state sees itself
    assert att.tolist() == [0] * 4 + [0] * spec.lang_len + [1]
    assert not m2[0, L - 1] and not m2[0, 4 + spec.lang_len - 2]
    assert m2[0, 4 + spec.lang_len - 3] and m2[L - 1, L - 1]
