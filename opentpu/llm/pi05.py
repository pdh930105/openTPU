"""π0.5 on openTPU: the model's Spec and its numpy fp32 reference.

[π0.5](https://arxiv.org/abs/2504.16054) (Physical Intelligence; here lerobot's
`PI05Pytorch`) is a vision-language-action model built on PaliGemma:

- the prefix is PaliGemma's `gemma_2b` text stack (hidden 2048, 18 layers, MLP 16384,
  8 query heads and **one** KV head of head_dim 256): three 224x224 SigLIP images
  (256 tokens each) then the language prompt's 200 tokens, 968 rows in all, causal;
- the state is not a projection: the host discretizes it into 256 bins
  (`np.digitize(state, linspace(-1, 1, 257)[:-1]) - 1`, the openpi convention) and writes
  the bin indices into the prompt -- `Task: {text}, State: {s0 s1 ...};\\nAction: ` -- so
  the state's tokens are language tokens and the card has no `state_proj`;
- the suffix is the action expert, a narrower Gemma (`gemma_300m`: hidden 1024, 18
  layers, MLP 4096, the same 8:1 grouping and head_dim 256) whose **adaRMS** turns the
  flow step's time embedding into per-layer scale/shift/gate
  (`normalize(x) * (1 + scale) + shift`, then a gated residual `x + y * gate`); its
  layers read the PaliGemma stack's cached K/V directly -- the two stacks' head_dim and
  head count agree, so there is no cross re-projection (unlike SmolVLA);
- the chunk is 50 action steps of `max_action_dim` 32 columns, denoised by lerobot's
  `NOISE_AT_ONE` flow: `dt = -1/num_steps` (10), the step k at time `1.0 + k * dt`,
  `x <- x + dt * v`.

This file holds what the checkpoint's exact math defines, as lerobot's
`src/lerobot/policies/pi05` and `pi_gemma.py` define it:

- PaliGemma's text stack is Gemma: RMSNorm `x * (1 + w)`, GeGLU
  (`down(gelu_tanh(gate(x)) * up(x))`, `hidden_activation = "gelu_pytorch_tanh"`), RoPE
  with a 10_000 wavelength over the two halves of the head's channels, GQA (8 query
  heads over the one KV head), scaling `head_dim ** -0.5`;
- the expert is `PiGemma`: its input and post-attention norms have **no** learnable gain
  but a `dense` linear (1024 -> 3072) whose three chunks are `scale`, `shift`, `gate`
  applied to the plain RMS-normalized rows; the final norm is the same with its gate
  unused; both residual adds are gated;
- the attention masks are lerobot's `make_att_2d_masks`: the prefix is causal among
  itself (every kind 0), the suffix's kinds are `[1, 0, ..., 0]` so its 50 rows see each
  other **bidirectionally**, and every suffix row sees every valid prefix row;
- the readout: the expert's final norm's 50 rows through `action_out_proj` (1024 -> 32).

The checkpoint's language embedding is tied: it holds no `embed_tokens`, only
`paligemma.lm_head.weight` (257152 x 2048), which `load_weights` also exposes as the
embedding table. The expert's own `lm_head` is never read at inference; the plan drops
it, the reference keeps it in the dict.

Weights are float32 numpy under the checkpoint's names with the
`model.paligemma_with_expert.` wrapper stripped. `Reference.from_hf` reads a lerobot
policy directory; torch and lerobot are the oracle's (tools/pi05_hf.py runs them side by
side). The card's routing under an 8 GiB DRAM -- bf16, ~6.5 GiB -- is tools/pi05_plan.py.

The card's side (SmolVLA's structure: `Image` / `Vision` / `Prefix` / `TextStack` /
`Expert` / `Policy` / `PolicyEngine`) reuses SmolVLA's generic kernels and helpers
(kernels/vit.py's phases, kernels/mlp.py's `swiglu_down` with Gemma's GeGLU, the attention
and RoPE tiles of opentpu/llm/smolvla.py). Two things are pi0.5's own: the expert's
adaRMS (the condition's `dense` runs on the card, its scale/shift/gate broadcast over the
chunk's 50 rows) and the expert's attention, which reads the PaliGemma stack's K/V
directly -- the two stacks' head count and head_dim agree, so there is no cross
re-projection and the cache is one per layer, the text stack's rows first and the expert's
appended after them.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .. import fp32 as F
from .. import language as ol
from .. import quant as Q
from ..compiler import Affine, QTensor, Tensor as DevTensor, k_scale_bytes
from ..kernels.attention import Additive, Blocks
from ..kernels.lib import gelu_tanh, silu as _silu
from ..kernels.mlp import swiglu_down
from ..kernels.vit import VitKV, row_groups, vit_append
from .qwen3 import ATTN_BLOCK, _Bump, _padded, _rope_rows_padded
from .smolvla import (FORMAT_BITS, NATIVE_BITS, ROPE_WAVELENGTH, Tensor, _area_rope,
                      _attend_group, _pad_cols, _prefix_norm, _run, _suffix_blocks, _tdesc,
                      apply_rope, attend, default_cfg, euler, from_hf_shape,
                      gelu_pytorch_tanh, hf_snapshot, layer_norm, linear,
                      make_att_2d_masks, read_safetensors, read_safetensors_headers, silu,
                      time_embedding)

CHECKPOINT_PREFIX = "model.paligemma_with_expert."
PALIGEMMA_HUB = "google/paligemma-3b-pt-224"
VISION_PATCH = 14

# openpi's get_config: width, depth, mlp_dim, num_heads, num_kv_heads, head_dim
GEMMA_VARIANTS = {"gemma_300m": (1024, 18, 4096, 8, 1, 256),
                  "gemma_2b": (2048, 18, 16384, 8, 1, 256)}

STATE_BINS = 256                # the state's discretization (openpi's PaligemmaTokenizer)


def _policy_file(policy_dir) -> Path:
    """The policy's own weights: `model.safetensors` (the hub's name), else the one
    safetensors file that holds the model rather than the normalizer's statistics."""
    policy_dir = Path(policy_dir)
    if (policy_dir / "model.safetensors").is_file():
        return policy_dir / "model.safetensors"
    for p in sorted(policy_dir.glob("*.safetensors")):
        if "processor" not in p.name:
            return p
    raise FileNotFoundError(f"no model safetensors under {policy_dir}")


@dataclass
class Spec:
    """π0.5's shapes, as lerobot's PI05Config and openpi's `get_gemma_config` name them."""
    hidden: int                    # PaliGemma's text hidden_size (2048)
    expert_hidden: int             # the expert's width (1024)
    intermediate: int              # PaliGemma's MLP width (16384)
    expert_intermediate: int       # the expert's MLP width (4096)
    heads: int                     # query heads (8)
    kv_heads: int                  # KV heads (1)
    head: int                      # head_dim (256)
    layers: int                    # PaliGemma's depth (18)
    expert_layers: int             # the expert's depth (18)
    eps: float                     # Gemma's rms_norm_eps (1e-6)
    chunk: int                     # chunk_size, the suffix's rows (50)
    steps: int                     # num_inference_steps, the Euler steps (10)
    action_dim: int                # max_action_dim, the chunk's columns (32)
    state_dim: int                 # max_state_dim, the discretized prompt's width (32)
    lang_len: int                  # tokenizer_max_length (200)
    images: int                    # image slots (3: two cameras + one empty)
    image_tokens: int              # tokens an image slot (256)
    min_period: float
    max_period: float

    @property
    def prefix_len(self) -> int:
        """The prefix's rows: the images' tokens then the language's."""
        return self.images * self.image_tokens + self.lang_len

    @property
    def group(self) -> int:
        return self.heads // self.kv_heads

    @staticmethod
    def from_hf(policy_dir) -> "Spec":
        """The Spec of a lerobot π0.5 policy directory (its config.json)."""
        c = json.loads((Path(policy_dir) / "config.json").read_text())
        hidden, depth, mlp, heads, kv, head = GEMMA_VARIANTS[c["paligemma_variant"]]
        eh, ed, emlp, eheads, ekv, ehead = GEMMA_VARIANTS[c["action_expert_variant"]]
        res = c["image_resolution"]
        return Spec(hidden=hidden, expert_hidden=eh, intermediate=mlp,
                    expert_intermediate=emlp, heads=heads, kv_heads=kv, head=head,
                    layers=depth, expert_layers=ed, eps=1e-6, chunk=c["chunk_size"],
                    steps=c["num_inference_steps"], action_dim=c["max_action_dim"],
                    state_dim=c["max_state_dim"], lang_len=c["tokenizer_max_length"],
                    images=sum(1 for f in c["input_features"].values()
                               if f.get("type") == "VISUAL"),
                    image_tokens=(res[0] // VISION_PATCH) * (res[1] // VISION_PATCH),
                    min_period=c["min_period"], max_period=c["max_period"])

    def inner_dimensions(self, vision: "VisionSpec | None" = None) -> dict:
        """The MM's K widths by stage: the text stack's (q/k/v/MLP ins), the expert's
        (its projections and MLP), and with a VisionSpec the tower's and the
        connector's."""
        ks = {"text": (self.hidden, self.kv_heads * self.head, self.intermediate),
              "expert": (self.expert_hidden, self.kv_heads * self.head,
                         self.expert_intermediate)}
        if vision is not None:
            ks["tower"] = (vision.hidden, vision.intermediate)
            ks["connector"] = (vision.hidden,)
        return ks

    def check(self, cfg, vision: "VisionSpec | None" = None) -> None:
        """Does the model map onto the openTPU design `cfg`? The same gates SmolVLA's
        Spec checks (nothing must divide; the plan's chunk padding heals any width):
        the 8:1 query group against the MXU's columns and every stage's inner K against
        the ACT RAM's depth."""
        bad = []
        if self.group > cfg.MCOLS:
            bad.append(f"query group {self.group} > MXU columns {cfg.MCOLS}")
        for stage, dims in self.inner_dimensions(vision).items():
            for k in dims:
                if k > cfg.ACT_BLOCKS * cfg.D:
                    bad.append(f"{stage}'s inner dimension {k} > ACT RAM "
                               f"{cfg.ACT_BLOCKS * cfg.D} ({cfg.ACT_BLOCKS} blocks of D {cfg.D})")
        if bad:
            raise ValueError("pi0.5 does not map onto this openTPU design: " + "; ".join(bad))

    def image(self, cfg, W: dict, cap: int | None = None, wformat: str = "int8",
              vision: "VisionSpec | None" = None, rows: int | None = None, npatch: int = 256,
              embed: str = "host") -> "Image":
        """The card's DRAM image (Image): the checkpoint's tensors (W, load_weights') at byte
        addresses in the run's format, the two stacks' shared K/V cache and the policy's
        work areas. The vision side (the tower's and the projector's work areas) joins with
        `vision` (VisionSpec); the image is one slice's (the policy runs on one)."""
        return Image(self, cfg, W, cap=cap, wformat=wformat, vision=vision, rows=rows,
                     npatch=npatch, embed=embed)


@dataclass
class VisionSpec:
    """PaliGemma's SigLIP-So400m tower and its projector, as PaliGemma's vision_config
    names them: 27 layers of width 1152 with 16 heads of head_dim 72 (not a multiple of
    the card's D 128 -- the plan pads the 72 to 128 and repacks), a 14-pixel patch conv,
    the learned 256-row position table, and one Linear into the text width."""
    hidden: int                    # 1152
    heads: int                     # 16
    head: int                      # 72 (hidden // heads)
    layers: int                    # 27
    intermediate: int              # 4304
    channels: int                  # 3
    patch: int                     # 14
    image_size: int                # 224
    act: str                       # hidden_act ("gelu_pytorch_tanh")
    ln_eps: float                  # layer_norm_eps (1e-6)
    text_hidden: int               # the projector's output (2048)

    @property
    def tokens(self) -> int:
        return (self.image_size // self.patch) ** 2

    @staticmethod
    def from_hf(vlm_dir=None) -> "VisionSpec":
        """The tower's shapes from PaliGemma's hub config (the policy's own config names
        only the variants; the weights live in the policy's file)."""
        if vlm_dir is None:
            vlm_dir = hf_snapshot(PALIGEMMA_HUB)
        v = json.loads((Path(vlm_dir) / "config.json").read_text())
        c = v["vision_config"]
        return VisionSpec(hidden=c["hidden_size"], heads=c["num_attention_heads"],
                          head=c["hidden_size"] // c["num_attention_heads"],
                          layers=c["num_hidden_layers"],
                          intermediate=c["intermediate_size"],
                          channels=c.get("num_channels", 3), patch=c["patch_size"],
                          image_size=c.get("image_size", 224),
                          act=c.get("hidden_act", "gelu_pytorch_tanh"),
                          ln_eps=c.get("layer_norm_eps", 1e-6),
                          text_hidden=v["text_config"]["hidden_size"])

    def inner_dimensions(self) -> tuple:
        return (self.hidden, self.intermediate)


def load_weights(policy_dir) -> dict:
    """The checkpoint as float32 numpy arrays under the reference's names: the
    `model.paligemma_with_expert.` wrapper stripped (and the wrapper's own `model.*`
    projections' `model.`), and the tied language embedding exposed as
    `paligemma.model.language_model.embed_tokens.weight` (the file holds only
    `paligemma.lm_head.weight`). The expert's unused `lm_head` stays in the dict -- the
    plan drops it."""
    weights = {}
    for k, x in read_safetensors(_policy_file(policy_dir)).items():
        if k.startswith(CHECKPOINT_PREFIX):
            k = k[len(CHECKPOINT_PREFIX):]
        elif k.startswith("model."):
            k = k[len("model."):]
        weights[k] = x
    weights["paligemma.model.language_model.embed_tokens.weight"] = \
        weights["paligemma.lm_head.weight"]
    return weights


# ---- the card's placement ------------------------------------------------------------

TEXT = "paligemma.model.language_model."          # PaliGemma's Gemma stack
TOWER = "paligemma.model.vision_tower.vision_model."
PROJ = "paligemma.model.multi_modal_projector."
EXPERT = "gemma_expert.model."                    # the action expert's PiGemma stack
# the expert's readout is the language head of a model that never predicts a token:
# `gemma_expert.lm_head.weight` (257152 x 1024, 502 MiB bf16) is in the checkpoint and is
# never read at inference (the expert's rows go to `action_out_proj`), so the plan drops it
DROP = ("gemma_expert.lm_head.weight",)


def stage_of(name: str) -> str:
    """The stage a canonical tensor belongs to: the tower's and the connector's (the
    images' math, once a camera), the text stack's and its tied `lm_head` (once a prompt),
    the expert's (every Euler step), and the wrapper's heads (`action_in_proj`,
    `action_out_proj`, the two `time_mlp`s; once a step, 50 rows)."""
    if name.startswith(TOWER):
        return "tower"
    if name.startswith(PROJ):
        return "connector"
    if name.startswith(EXPERT):
        return "expert"
    if name.startswith(TEXT) or name == "paligemma.lm_head.weight":
        return "text"
    return "heads"


@dataclass
class Placement:
    """The card's tensor placement plan of one π0.5 checkpoint, before any kernels: the
    tensors by stage with their per-format placed sizes, against an openTPU `Config` (the
    design point the padding follows: K chunks of `cfg.S * cfg.D`; DRAM per slice
    `cfg.DRAM_BYTES`). `Tensor` and the shape/PAD rules are SmolVLA's (opentpu/llm/
    smolvla.py): a matrix's K is padded to a whole chunk, a vector stays verbatim.

    The checkpoint's `embed_tokens` is tied to `paligemma.lm_head.weight`; the plan keeps
    that table as the text stage's `embed_embeddings` -- `host_embed_bytes` is what the
    card saves if the host gathers a prompt's rows instead (the recommendation: 200 rows
    of a 257152-row table per step, the host already owns the tokenizer)."""

    cfg: "Config"
    tensors: list                # [Tensor], the checkpoint's names with the wrapper stripped
    pads: dict                   # tensor name -> the last axis's (width, padded) where padded
    stages: tuple                # "tower", "connector", "text", "expert", "heads"
    dropped: tuple               # the names DROP takes out of the checkpoint

    EMBEDDING = "paligemma.lm_head.weight"

    @classmethod
    def from_checkpoint(cls, policy_dir, wformat="bf16", cfg=None) -> "Placement":
        """The checkpoint's inventory: `read_safetensors_headers`' shapes without the
        weights, the wrapper stripped as `load_weights` strips it, staging by `stage_of`,
        the K padding to the design's chunks."""
        from ..isasim import Config as Cf              # noqa: F401  (the fields' types only)
        if wformat not in FORMAT_BITS:
            raise ValueError(f"an unsupported uniform format: {wformat}")
        cfg = cfg or default_cfg()                     # the target card's by default
        inv, dropped = {}, []
        for name, (shape, dtype, _n) in read_safetensors_headers(
                _policy_file(policy_dir)).items():
            if name.startswith(CHECKPOINT_PREFIX):
                name = name[len(CHECKPOINT_PREFIX):]
            elif name.startswith("model."):
                name = name[len("model."):]
            if name in DROP:
                dropped.append(name)
                continue
            inv[name] = (shape, dtype)
        chunk = cfg.S * cfg.D
        tensors, pads = [], {}
        for name, (shape, dtype) in inv.items():
            shape = from_hf_shape(shape)              # the patch conv's (out, c * kh * kw)
            kpad = 0
            if len(shape) > 1:
                pad = (-shape[-1]) % chunk
                if pad:
                    pads[name] = (shape[-1], shape[-1] + pad)
                    kpad = shape[-1] + pad
            tensors.append(Tensor(name, shape, dtype, stage_of(name), wformat, kpad))
        order = ("tower", "connector", "text", "expert", "heads")
        tensors.sort(key=lambda t: (order.index(t.stage), t.name))
        return cls(cfg, tensors, pads, tuple(s for s in order if s in {t.stage for t in tensors}),
                   tuple(dropped))

    def stage(self, name):
        """The stage's tensors."""
        return [t for t in self.tensors if t.stage == name]

    def placed_bytes(self, stage=None) -> int:
        """The placement's bytes: the K-padded rows in the run's format."""
        return sum(t.bytes() for t in (self.tensors if stage is None else self.stage(stage)))

    def native_bytes(self) -> int:
        return sum(t.native_bytes() for t in self.tensors)

    def host_embed_bytes(self) -> int:
        """The tied embedding table's placed bytes: what the card saves when the host
        gathers the prompt's rows (one `[lang_len, hidden]` gather a step)."""
        return sum(t.bytes() for t in self.tensors if t.name == self.EMBEDDING)

    def fits(self) -> bool:
        """The placed bytes against this design's DRAM, total over the slices."""
        return self.placed_bytes() <= self.cfg.S * self.cfg.DRAM_BYTES

    def pieces(self, slot_bytes, stages=None) -> list:
        """The staged tensors: (tensor, its pieces' count, one piece's rows), a tensor
        whose placed bytes exceed the slot's byte budget cut along its rows."""
        out = []
        for t in self.tensors:
            if stages is not None and t.stage not in stages:
                continue
            b = t.bytes()
            if b <= slot_bytes:
                continue
            rows = max(1, slot_bytes // ((t.k * FORMAT_BITS[t.fmt] + 7) // 8))
            out.append((t.name, -(-t.rows // rows), rows))
        return out


# ---- the numpy math the reference needs beyond SmolVLA's helpers ----------------------


def gemma_norm(x, w, eps):
    """Gemma's RMSNorm: the unit-RMS rows times `1 + w` (transformers multiplies the
    float32 normalization by the gain plus one, not by the gain)."""
    return rmsnorm_unit(x, eps) * (np.float32(1.0) + w)


def rmsnorm_unit(x, eps):
    """The plain RMS normalization `x / sqrt(mean(x^2) + eps)` (no gain)."""
    v = (x.astype(np.float32) ** 2).mean(-1, keepdims=True) + np.float32(eps)
    return x / np.sqrt(v)


def ada_rmsnorm(x, w, b, cond, eps):
    """PiGemma's adaptive RMSNorm: the plain normalized rows times `(1 + scale) + shift`
    and the gate, where `scale, shift, gate` are the `dense(cond)` linear's three chunks
    (cond [B, H] or [B, 1, H]). Returns (rows, gate [B, 1, H])."""
    mod = linear(np.asarray(cond, np.float32), w, b)          # [B, 1 or none, 3H]
    if mod.ndim == 3:
        mod = mod[:, 0]
    scale, shift, gate = np.split(mod, 3, axis=-1)
    x = rmsnorm_unit(x, eps) * (np.float32(1.0) + scale[:, None, :]) + shift[:, None, :]
    return x, gate[:, None, :]


def gated(x, y, gate):
    """`_gated_residual`: `x + y * gate` (the gate [B, 1, H] broadcasts over rows)."""
    return x + y * gate if gate is not None else x + y


def geglu(x, gate, up, down):
    """Gemma's GeGLU MLP: `down(gelu_tanh(gate(x)) * up(x))`."""
    return linear(gelu_pytorch_tanh(linear(x, gate)) * linear(x, up), down)


# ---- the reference -------------------------------------------------------------------

class Reference:
    """The numpy fp32 π0.5 inference: the prefix's PaliGemma runs (a K/V cache), one
    denoising step of the expert over it, and the flow's Euler steps.

    Weight names are the checkpoint's with `model.paligemma_with_expert.` stripped:
    `paligemma.model.language_model.layers.{i}.{input_layernorm.weight,
    post_attention_layernorm.weight, self_attn.{q,k,v,o}_proj.weight,
    mlp.{gate,up,down}_proj.weight}`, `paligemma.model.language_model.norm.weight`,
    `paligemma.model.language_model.embed_tokens.weight` (the tied `lm_head`), the
    expert's `gemma_expert.model.layers.{i}.{input_layernorm.dense.{weight,bias},
    post_attention_layernorm.dense.{weight,bias}, self_attn.*, mlp.*}`,
    `gemma_expert.model.norm.dense.*`, and the wrapper's `action_in_proj`,
    `action_out_proj`, `time_mlp_in`, `time_mlp_out`.
    """

    def __init__(self, spec: Spec, weights: dict):
        self.spec, self.w = spec, weights

    @classmethod
    def from_hf(cls, policy_dir) -> "Reference":
        return cls(Spec.from_hf(policy_dir), load_weights(policy_dir))

    # -- the prefix: PaliGemma's text stack --------------------------------------------

    def embed_prefix(self, lang_tokens, lang_pad, images, image_masks=None):
        """lerobot's embed_prefix in numpy: each image slot's rows (the vision stage's
        output, already in the text width) under its [B] mask, then the language
        tokens' tied-embedding rows under `lang_pad`. The language rows carry Gemma's
        embedding scale, `sqrt(hidden_size)` (the tokenizer's `GemmaScaledWordEmbedding`);
        the image rows do not (the projector's output goes into the sequence unscaled).
        The checkpoint's bf16 buffer holds `embed_scale` rounded (45.25 for sqrt(2048) =
        45.2548), so an oracle that runs fp32 still shows ~8e-5 on these rows."""
        s = self.spec
        embs, pad = [], []
        if image_masks is None:
            image_masks = [np.ones(np.shape(im)[0], bool) for im in images]
        for im, m in zip(images, image_masks, strict=True):
            im = np.asarray(im, np.float32)
            embs.append(im)
            pad.append(np.broadcast_to(np.asarray(m, bool)[:, None], im.shape[:2]))
        table = self.w["paligemma.model.language_model.embed_tokens.weight"]
        lang = table[np.asarray(lang_tokens, np.int64)]
        lang = lang * np.float32(math.sqrt(s.hidden))
        embs.append(lang)
        pad.append(np.asarray(lang_pad, bool))
        return np.concatenate(embs, axis=1), np.concatenate(pad, axis=1)

    def prefix(self, embs, pad):
        """PaliGemma's prefill: each layer's Gemma block over the prefix, causal and
        masked by `pad`. Returns (cache, pos, out): the per-layer (key, value) -- keys
        post-RoPE --, the position ids, and the final norm's rows."""
        s = self.spec
        b, length, _ = embs.shape
        pos = np.cumsum(pad.astype(np.int64), axis=1) - 1
        mask = make_att_2d_masks(pad, np.zeros((b, length), np.int64))
        x, cache = np.asarray(embs, np.float32), []
        for i in range(s.layers):
            n = f"paligemma.model.language_model.layers.{i}"
            h = gemma_norm(x, self.w[f"{n}.input_layernorm.weight"], s.eps)
            q = linear(h, self.w[f"{n}.self_attn.q_proj.weight"]).reshape(
                b, length, s.heads, s.head)
            k = linear(h, self.w[f"{n}.self_attn.k_proj.weight"]).reshape(
                b, length, s.kv_heads, s.head)
            v = linear(h, self.w[f"{n}.self_attn.v_proj.weight"]).reshape(
                b, length, s.kv_heads, s.head)
            q, k = apply_rope(q, pos), apply_rope(k, pos)
            o = linear(attend(q, k, v, mask, s.head),
                       self.w[f"{n}.self_attn.o_proj.weight"])
            x = x + o
            x = x + geglu(gemma_norm(x, self.w[f"{n}.post_attention_layernorm.weight"], s.eps),
                          self.w[f"{n}.mlp.gate_proj.weight"],
                          self.w[f"{n}.mlp.up_proj.weight"],
                          self.w[f"{n}.mlp.down_proj.weight"])
            cache.append((k, v))
        out = gemma_norm(x, self.w["paligemma.model.language_model.norm.weight"], s.eps)
        return cache, pos, out

    # -- the suffix: the action expert -------------------------------------------------

    def embed_suffix(self, x_t, time):
        """lerobot's embed_suffix: the chunk's noisy actions through `action_in_proj`,
        and the step's time through the sinusoidal table and the two `time_mlp`s with
        silu each (the result is the adaRMS condition, **not** added to the rows).
        Returns (rows [B, chunk, expert_hidden], cond [B, 1, expert_hidden])."""
        s = self.spec
        action = linear(np.asarray(x_t, np.float32), self.w["action_in_proj.weight"],
                        self.w["action_in_proj.bias"])
        t = time_embedding(np.asarray(time, np.float64), s.expert_hidden,
                           s.min_period, s.max_period)
        cond = silu(linear(t, self.w["time_mlp_in.weight"], self.w["time_mlp_in.bias"]))
        cond = silu(linear(cond, self.w["time_mlp_out.weight"], self.w["time_mlp_out.bias"]))
        return action, cond

    def denoise_step(self, cache, prefix_pad, x_t, time):
        """One flow step: the expert's 50 rows over the prefix's cached K/V plus their
        own keys (all bidirectional, every row seeing every valid prefix row), the
        adaRMS gates driving both residuals. Returns v_t [B, chunk, action_dim]."""
        s = self.spec
        b, prefix_len = prefix_pad.shape
        suf, cond = self.embed_suffix(x_t, time)
        chunk = s.chunk
        prefix_2d = np.broadcast_to(prefix_pad[:, None, :], (b, chunk, prefix_len))
        suffix_2d = make_att_2d_masks(
            np.ones((b, chunk), bool),
            np.broadcast_to(np.array([1] + [0] * (chunk - 1), np.int64)[None], (b, chunk)))
        mask = np.concatenate([prefix_2d, suffix_2d], axis=2)
        pos = prefix_pad.astype(np.int64).sum(-1, keepdims=True) + np.arange(chunk)[None]
        x = suf
        for i in range(s.layers):
            n = f"gemma_expert.model.layers.{i}"
            h, gate = ada_rmsnorm(x, self.w[f"{n}.input_layernorm.dense.weight"],
                                  self.w[f"{n}.input_layernorm.dense.bias"], cond, s.eps)
            q = linear(h, self.w[f"{n}.self_attn.q_proj.weight"]).reshape(
                b, chunk, s.heads, s.head)
            k = linear(h, self.w[f"{n}.self_attn.k_proj.weight"]).reshape(
                b, chunk, s.kv_heads, s.head)
            v = linear(h, self.w[f"{n}.self_attn.v_proj.weight"]).reshape(
                b, chunk, s.kv_heads, s.head)
            q, k = apply_rope(q, pos), apply_rope(k, pos)
            pk, pv = cache[i]
            o = linear(attend(q, np.concatenate([pk, k], axis=1),
                              np.concatenate([pv, v], axis=1), mask, s.head),
                       self.w[f"{n}.self_attn.o_proj.weight"])
            x = gated(x, o, gate)
            h, gate = ada_rmsnorm(x, self.w[f"{n}.post_attention_layernorm.dense.weight"],
                                  self.w[f"{n}.post_attention_layernorm.dense.bias"], cond, s.eps)
            x = gated(x, geglu(h, self.w[f"{n}.mlp.gate_proj.weight"],
                               self.w[f"{n}.mlp.up_proj.weight"],
                               self.w[f"{n}.mlp.down_proj.weight"]), gate)
        h, _ = ada_rmsnorm(x, self.w["gemma_expert.model.norm.dense.weight"],
                           self.w["gemma_expert.model.norm.dense.bias"], cond, s.eps)
        return linear(h, self.w["action_out_proj.weight"], self.w["action_out_proj.bias"])

    def sample_actions(self, lang_tokens, lang_pad, images, image_masks, noise,
                       steps=None):
        """lerobot's sample_actions in numpy: the prefix's prefill fills the cache, then
        `euler` takes the noise at time 1 to the chunk at time 0."""
        steps = steps or self.spec.steps
        embs, pad = self.embed_prefix(lang_tokens, lang_pad, images, image_masks)
        cache, _, _ = self.prefix(embs, pad)
        return euler(lambda x, t: self.denoise_step(cache, pad, x, t), noise, steps)


class VisionReference:
    """The numpy fp32 PaliGemma vision stage: the SigLIP tower (27 layers, width 1152,
    16 heads of 72) and the projector, lerobot's `embed_image`'s
    `paligemma.model.get_image_features(pixel_values).pooler_output`.

    The tower is standard SigLIP: a 14-pixel patch conv (no class token), the learned
    256-row position table added in raster order, LayerNorm -> attention -> residual,
    LayerNorm -> fc1 -> gelu_pytorch_tanh -> fc2 -> residual, then the post-LayerNorm.
    The projector is one biased Linear into PaliGemma's 2048. Weight names are the
    checkpoint's with the wrapper stripped:
    `paligemma.model.vision_tower.vision_model.{embeddings.patch_embedding.*,
    embeddings.position_embedding.weight, encoder.layers.{i}.*, post_layernorm.*}` and
    `paligemma.model.multi_modal_projector.linear.*`."""

    BASE = "paligemma.model.vision_tower.vision_model."
    PROJ = "paligemma.model.multi_modal_projector.linear."

    def __init__(self, spec: VisionSpec, weights: dict):
        self.spec, self.w = spec, weights

    @classmethod
    def from_hf(cls, policy_dir, vlm_dir=None) -> "VisionReference":
        return cls(VisionSpec.from_hf(vlm_dir), load_weights(policy_dir))

    def embeddings(self, pixel_values):
        """The patch conv and the raster-order position table. Returns [B, 256, 1152]."""
        s = self.spec
        b, ch, h, w = np.asarray(pixel_values, np.float32).shape
        hp, wp = h // s.patch, w // s.patch
        x = pixel_values.reshape(b, ch, hp, s.patch, wp, s.patch)
        x = x.transpose(0, 2, 4, 1, 3, 5).reshape(b, hp * wp, ch * s.patch * s.patch)
        kernel = self.w[self.BASE + "embeddings.patch_embedding.weight"]
        bias = self.w[self.BASE + "embeddings.patch_embedding.bias"]
        x = linear(x, kernel.reshape(s.hidden, -1), bias)
        table = self.w[self.BASE + "embeddings.position_embedding.weight"]
        return x + table[None, :x.shape[1]]

    def tower(self, pixel_values):
        """The 27 SigLIP layers through the post-LayerNorm. Returns [B, 256, 1152]."""
        s = self.spec
        x = self.embeddings(np.asarray(pixel_values, np.float32))
        b, n, _ = x.shape
        mask = np.ones((b, n, n), bool)
        for i in range(s.layers):
            n0 = self.BASE + f"encoder.layers.{i}"
            h1 = layer_norm(x, self.w[f"{n0}.layer_norm1.weight"],
                            self.w[f"{n0}.layer_norm1.bias"], s.ln_eps)
            q = linear(h1, self.w[f"{n0}.self_attn.q_proj.weight"],
                       self.w[f"{n0}.self_attn.q_proj.bias"]).reshape(b, n, s.heads, s.head)
            k = linear(h1, self.w[f"{n0}.self_attn.k_proj.weight"],
                       self.w[f"{n0}.self_attn.k_proj.bias"]).reshape(b, n, s.heads, s.head)
            v = linear(h1, self.w[f"{n0}.self_attn.v_proj.weight"],
                       self.w[f"{n0}.self_attn.v_proj.bias"]).reshape(b, n, s.heads, s.head)
            o = linear(attend(q, k, v, mask, s.head),
                       self.w[f"{n0}.self_attn.out_proj.weight"],
                       self.w[f"{n0}.self_attn.out_proj.bias"])
            x = x + o
            h2 = layer_norm(x, self.w[f"{n0}.layer_norm2.weight"],
                            self.w[f"{n0}.layer_norm2.bias"], s.ln_eps)
            x = x + linear(gelu_pytorch_tanh(linear(h2, self.w[f"{n0}.mlp.fc1.weight"],
                                                    self.w[f"{n0}.mlp.fc1.bias"])),
                           self.w[f"{n0}.mlp.fc2.weight"], self.w[f"{n0}.mlp.fc2.bias"])
        return layer_norm(x, self.w[self.BASE + "post_layernorm.weight"],
                          self.w[self.BASE + "post_layernorm.bias"], s.ln_eps)

    def project(self, x):
        """The biased Linear into PaliGemma's text width."""
        return linear(x, self.w[self.PROJ + "weight"], self.w[self.PROJ + "bias"])

    def forward(self, pixel_values):
        """The whole stage: `tower` then `project`, lerobot's `embed_image`."""
        return self.project(self.tower(pixel_values))


# ---- the host's preprocessing --------------------------------------------------------

def resize_with_pad_centered(img, height: int, width: int, pad_value: float = 0.0):
    """openpi/lerobot's `resize_with_pad_torch` (the π0.5 convention): [c, h, w] fp32 to
    [c, height, width] with the aspect kept (ratio = max of the two, bilinear at
    align_corners=False's half-pixel centers, clamped to [0, 1]) and the result padded
    to the **center** with `pad_value` (SmolVLA's `resize_with_pad` pads left and top)."""
    img = np.asarray(img, np.float32)
    c, h, w = img.shape
    ratio = max(w / width, h / height)
    rh, rw = int(h / ratio), int(w / ratio)
    if (rh, rw) != (h, w):
        ys = (np.arange(rh, dtype=np.float64) + 0.5) * (h / rh) - 0.5
        xs = (np.arange(rw, dtype=np.float64) + 0.5) * (w / rw) - 0.5
        y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
        y0c, x0c = np.clip(y0, 0, h - 1), np.clip(x0, 0, w - 1)
        y1c, x1c = np.clip(y0 + 1, 0, h - 1), np.clip(x0 + 1, 0, w - 1)
        wy, wx = ys - y0, xs - x0
        a = img[:, y0c][:, :, x0c]
        b = img[:, y0c][:, :, x1c]
        d = img[:, y1c][:, :, x0c]
        e = img[:, y1c][:, :, x1c]
        out = ((a * (1 - wy)[:, None] + d * wy[:, None]) * (1 - wx)[None, :]
               + (b * (1 - wy)[:, None] + e * wy[:, None]) * wx[None, :])
        img = np.clip(out, np.float32(0.0), np.float32(1.0))
    pad_h, pad_w = height - rh, width - rw
    if pad_h or pad_w:
        padded = np.full((c, height, width), np.float32(pad_value), np.float32)
        top, left = pad_h // 2, pad_w // 2
        padded[:, top:top + rh, left:left + rw] = img
        img = padded
    return img.astype(np.float32)


def prepare_images(images, size=(224, 224)) -> list:
    """`_preprocess_images`: every camera's pixels ([b, c, h, w] or [c, h, w]; fp32 [0, 1]
    or uint8) resized with centered padding to `size` and then [0, 1] -> [-1, 1] (SigLIP's
    range). Returns one [c, height, width] fp32 array a camera."""
    out = []
    for im in images:
        x = np.asarray(im, np.float32)
        if x.ndim == 4:
            x = x[0]
        if np.issubdtype(np.asarray(im).dtype, np.integer):
            x = x / np.float32(255.0)
        if x.shape[-2:] != tuple(size):
            x = resize_with_pad_centered(x, size[0], size[1])
        out.append(x * np.float32(2.0) - np.float32(1.0))
    return out


def empty_image(size=(224, 224), channels: int = 3):
    """The missing camera slot's pixels, lerobot's `ones_like(img) * -1` (already SigLIP's
    range, so it must not go through `prepare_images`)."""
    return np.full((channels, *size), np.float32(-1.0), np.float32)


def discretize_state(state, bins: int = STATE_BINS):
    """openpi's `PaligemmaTokenizer`: the normalized state's 256-bin indices
    (`np.digitize(x, linspace(-1, 1, 257)[:-1]) - 1`, i.e. 0 .. 255)."""
    edges = np.linspace(-1.0, 1.0, bins + 1)[:-1]
    return np.digitize(np.asarray(state, np.float32), edges) - 1


def make_prompt(task: str, state, bins: int = STATE_BINS) -> str:
    """`Pi05PrepareStateTokenizerProcessorStep`'s prompt: the task cleaned (underscores
    and newlines to spaces), then the state's bin indices."""
    cleaned = task.strip().replace("_", " ").replace("\n", " ")
    values = " ".join(map(str, np.asarray(discretize_state(state, bins)).ravel()))
    return f"Task: {cleaned}, State: {values};\nAction: "


def tokenizer(vlm_dir=None):
    """PaliGemma's tokenizer (GemmaTokenizer, vocab 257152, pad id 0), padded on the
    right -- the policy preprocessor's `padding_side` is `"right"`."""
    from transformers import AutoTokenizer
    if vlm_dir is None:
        vlm_dir = hf_snapshot(PALIGEMMA_HUB)
    tok = AutoTokenizer.from_pretrained(str(vlm_dir), local_files_only=True)
    tok.padding_side = "right"
    return tok


def tokenize(prompts, max_length: int = 200, tok=None):
    """The tokenizer step: [B] prompts -> (ids [B, max_length] int64, mask [B,
    max_length] bool), right-padded and truncated to `max_length`."""
    tok = tok or tokenizer()
    batch = tok(list(prompts), padding="max_length", max_length=max_length,
                truncation=True, return_tensors="np")
    ids = np.asarray(batch["input_ids"], np.int64)
    mask = np.asarray(batch["attention_mask"], np.bool_)
    return ids, mask


def load_norm_stats(policy_dir) -> dict:
    """The policy preprocessor's MEAN_STD statistics: `state_mean`/`state_std` and
    `action_mean`/`action_std` (the 7 real state and action columns), read from the
    normalizer safetensors the checkpoint ships beside its weights."""
    names = {"observation.state.mean": "state_mean", "observation.state.std": "state_std",
             "action.mean": "action_mean", "action.std": "action_std"}
    stats = {}
    for p in sorted(Path(policy_dir).glob("*processor*.safetensors")):
        for k, v in read_safetensors(p).items():
            if k in names:
                stats[names[k]] = v
    return stats


def normalize_state(state, stats) -> np.ndarray:
    """MEAN_STD: `(x - mean) / std`."""
    return ((np.asarray(state, np.float32) - stats["state_mean"])
            / (stats["state_std"] + np.float32(1e-8)))


def unnormalize_actions(actions, stats) -> np.ndarray:
    """The postprocessor's inverse MEAN_STD on the chunk's first `len(mean)` columns."""
    mean, std = stats["action_mean"], stats["action_std"]
    n = mean.shape[0]
    out = np.array(actions, np.float32, copy=True)
    out[..., :n] = out[..., :n] * (std + np.float32(1e-8)) + mean
    return out


# ---- the card's DRAM image ----------------------------------------------------------

WEIGHT_FORMATS = ("int8", "int4", "fp4", "nvfp4")    # the MXU's (quantize_mxu). The plan's
# "bf16" is a storage probe only: the MXU streams no bf16 weights (isa.WFORMATS), so the
# 8 GiB card's budget buys the caches and the areas, the weights stay int8.

EMBED_TABLE = "paligemma.lm_head.weight"             # the tied language embedding
EMBED_ALIAS = "paligemma.model.language_model.embed_tokens.weight"   # load_weights' copy


def embed_table(W) -> np.ndarray:
    """The tied language embedding's rows (the checkpoint holds only `paligemma.lm_head`;
    `load_weights` also exposes it as `embed_tokens`)."""
    return W[EMBED_ALIAS] if EMBED_ALIAS in W else W[EMBED_TABLE]


class Image:
    """π0.5's card DRAM image (one slice): the checkpoint's tensors (`W`, load_weights') at
    byte addresses in the Placement's order (tower, connector, text, expert, heads), every
    matrix quantized in the run's format with its K zero-padded to whole S * D chunks (the
    plan's paddings: the patch conv's 588 -> 640, the expert's action_in_proj 32 -> 128, the
    tower's fc2 4304 -> 4352), the norms and biases fp32 verbatim. The tower's fc1 is
    row-padded to the MLP's chunk too (4304 -> 4352: zero weight rows and a zero bias, and
    fc2's K is padded to the same width -- gelu_tanh(0) is 0, so the padded columns
    contribute nothing). The tower's LayerNorm biases fold into the next linears' (kernels/
    vit.py's layernorm_q has no bias; SmolVLA's rule: W (y + b) = W y + W b, exact).

    After the weights, the K/V cache the two stacks share -- one a layer, `cap` tokens: the
    PaliGemma stack's prefix rows first, the expert's chunk appended after them (the expert
    reads the prefix's K/V directly, the head counts and head_dims agree, so there is no
    cross re-projection and no fp32 copy of the cache) -- then the work areas: the tower's
    (the host's patch rows P and position rows E, the residual X, the heads' Q, the outputs
    O, the KV scratch), the projector's img, the prefix's rows and RoPE rows and additive
    mask tiles, the suffix's mask tiles and RoPE rows, the chunk's rows, the step's raw time
    row (the host's sinusoid), the card's condition row (suffix_embed's time mlp), the flow's
    x and the actions.

    The tied language embedding is gathered on the host (`embed="host"`, the recommendation:
    200 rows a step, the host owns the tokenizer); `embed="card"` places the table instead
    (the plan's parity). `load_weights`' `embed_tokens` alias and the expert's unused
    `lm_head` (DROP) are never placed. build() fills the image; `at` names every tensor's
    addresses, descriptors() gives the kernels' views."""

    def __init__(self, spec: Spec, cfg, W: dict, cap: int | None = None, wformat: str = "int8",
                 vision: "VisionSpec | None" = None, rows: int | None = None,
                 npatch: int = 256, embed: str = "host"):
        if wformat not in WEIGHT_FORMATS:
            raise ValueError(f"an unsupported weight format: {wformat} (the MXU's: "
                             f"{', '.join(WEIGHT_FORMATS)})")
        if cfg.S != 1:
            raise ValueError("the policy runs on one slice")
        if embed not in ("card", "host"):
            raise ValueError(f"the tied embedding: embed {embed!r} is 'card' or 'host'")
        spec.check(cfg, vision)
        s, D, chunk = spec, cfg.D, cfg.S * cfg.D
        self.spec, self.cfg, self.W = s, cfg, W
        self.wformat, self.vision, self.embed = wformat, vision, embed
        self.dp = -(-s.head // D) * D              # the padded head width (256: whole already)
        self.hp = s.hidden + (-s.hidden) % chunk   # the residual rows are the projections' K
        self.he = s.expert_hidden + (-s.expert_hidden) % chunk
        self.ha = -(-s.action_dim // chunk) * chunk
        self.npatch = npatch
        self.kp = 0 if vision is None else -(-(vision.channels * vision.patch ** 2) // chunk) * chunk
        self.tF = 0 if vision is None else -(-vision.intermediate // D) * D   # fc1's rows
        self.rows = s.images * npatch + s.lang_len if rows is None else rows
        if cap is None:
            cap = -(-(self.rows + s.chunk) // D) * D
        self.cap = cap
        if self.rows + s.chunk > cap:
            raise ValueError(f"the prefix's {self.rows} rows and the chunk's {s.chunk} exceed "
                             f"the cache's {cap}")
        # the prefix's query group: a layer's body holds ~4 residual-width tiles live (the
        # residual, the queries, the attention's and the o_proj's outputs) plus the
        # attention's state, so for a wide stack the group shrinks below the MXU's columns
        # (the mask tiles' rows and the row_groups' size; the weights then stream once a
        # group -- a one-time 15 s compute, the extra DRAM traffic is nothing)
        self.qg = min(cfg.MCOLS, max(1, cfg.TMEM_WORDS // (8 * self.hp)))
        order = ("tower", "connector", "text", "expert", "heads")
        inv, self.pads = [], {}
        for name, arr in W.items():
            if name == EMBED_ALIAS or name in DROP:
                continue
            if embed == "host" and name == EMBED_TABLE:
                continue
            st = stage_of(name)
            shape = from_hf_shape(tuple(np.shape(arr)))
            n, k = shape if len(shape) == 2 else (shape[0], 0)
            kp = k + (-k) % chunk if k else 0
            if st == "tower" and name.endswith("mlp.fc2.weight"):
                kp = max(kp, self.tF)     # fc2's K is the MLP's chunk axis (mlp_bias's w2)
            if kp != k:
                self.pads[name] = (k, kp)
            if st == "tower" and name.endswith(("mlp.fc1.weight", "mlp.fc1.bias")):
                n = self.tF               # the MLP's F, zero-padded (its gelu_tanh(0) is 0)
            inv.append((name, shape, st, kp, n))
        inv.sort(key=lambda t: (order.index(t[2]), t[0]))
        b = _Bump()
        self.tensors, self.at = [], {}
        for name, shape, st, kp, n in inv:
            if len(shape) == 2:
                sizes = (n * Q.row_bytes(kp, wformat, D), n * Q.scale_bytes(kp, wformat, D))
                addrs = (b.alloc(sizes[0]), b.alloc(sizes[1]))
            else:
                sizes, addrs = (4 * n, 0), (b.alloc(4 * n), 0)
            self.tensors.append((name, shape, st, kp, sizes, addrs, n))
            self.at[name] = addrs
        self.weights_end = b.next
        # the K/V cache the two stacks share (KVDesc's layout; the expert appends its chunk
        # after the prefix's rows, the text stack's attention is over the whole cap)
        self.kv, ksb = [], k_scale_bytes(self.dp, D)
        for _ in range(s.layers):
            heads = {}
            for h in range(s.kv_heads):
                heads[h] = {"k": b.alloc(cap * self.dp), "ks": b.alloc(cap * ksb),
                            "vt": b.alloc(self.dp * cap), "vs": b.alloc(4 * cap)}
            self.kv.append(VitKV(heads, cap, self.dp, D, cfg.S, 0, dv=s.head))
        self.kv_bytes = b.next - self.weights_end
        io = {}
        if vision is not None:
            C = vision.hidden
            io.update(P=b.alloc(4 * npatch * self.kp),      # the host's patch rows, window order
                      E=b.alloc(4 * npatch * C),            # the position table's rows (raster)
                      X=b.alloc(4 * npatch * C),            # the tower's residual
                      Q=b.alloc(4 * vision.heads * npatch * self.dp),
                      O=b.alloc(4 * npatch * C),
                      img=b.alloc(4 * npatch * s.hidden))   # the projector's out
            io["kv_tower"] = {h: {"k": b.alloc(npatch * self.dp), "ks": b.alloc(npatch * ksb),
                                  "vt": b.alloc(self.dp * npatch), "vs": b.alloc(4 * npatch)}
                              for h in range(vision.heads)}
        mc = cfg.MCOLS
        ng, nb = -(-self.rows // self.qg), -(-cap // ATTN_BLOCK)
        sg = -(-s.chunk // mc)
        io.update(prefix=b.alloc(4 * self.rows * self.hp),   # the host's prefix rows
                  rope=b.alloc(4 * self.rows * s.head),      # their RoPE rows (cos, sin)
                  # the prefix's additive mask tiles (kernels/attention.py's Additive): the
                  # query groups of qg rows x the key blocks of ATTN_BLOCK, a tile qg x
                  # (ATTN_BLOCK + 1) (its row stride's pad word)
                  mask=b.alloc(ng * nb * self.qg * (ATTN_BLOCK + 1) * 4),
                  # the suffix's: its chunk rows see the prefix's pads and their own rows (all
                  # bidirectional, every row every valid prefix row)
                  smask=b.alloc(sg * nb * mc * (ATTN_BLOCK + 1) * 4),
                  srope=b.alloc(4 * s.chunk * s.head),       # the suffix's RoPE rows (P + r)
                  chunk=b.alloc(4 * s.chunk * self.he),      # the expert's rows
                  time=b.alloc(4 * self.he),                 # the step's raw time row (host's)
                  cond=b.alloc(4 * self.he),                 # the card's condition row
                  x_t=b.alloc(4 * s.chunk * self.ha),        # the flow's x
                  act=b.alloc(4 * s.chunk * s.action_dim))   # the velocity, then the actions
        self.io = io
        self.nbytes = b.next
        if self.nbytes > cfg.DRAM_BYTES:
            raise MemoryError(f"the policy's image needs {self.nbytes / 2**20:.0f} MiB, "
                              f"DRAM_BYTES is {cfg.DRAM_BYTES / 2**20:.0f} MiB")

    def weight_bytes(self, stage=None) -> int:
        """The placed weights' bytes (data and scale rows), a stage's or the total."""
        return sum(sizes[0] + sizes[1] for name, shape, st, kp, sizes, addrs, n in self.tensors
                   if stage is None or st == stage)

    def build(self, W: dict | None = None) -> np.ndarray:
        """The DRAM image: every matrix quantized in place (Q.quantize_mxu over its K-padded
        rows, the tower's fc1 over its row-padded ones), the fp32 tensors verbatim (ftz), the
        caches and areas zero. The tower's LayerNorm biases fold into the next linears' (the
        Image's docstring)."""
        W = W or self.W
        D = self.cfg.D
        img = np.zeros(self.nbytes, np.uint8)

        def put(addr, a):
            v = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
            img[addr:addr + v.size] = v

        folded = {}
        if self.vision is not None:
            for i in range(self.vision.layers):
                p = f"{TOWER}encoder.layers.{i}."
                # LN1's bias into the projections of the normed rows (q, k, v; the out_proj
                # acts on the attention's output: its bias stays), LN2's into fc1's
                for n in ("q_proj", "k_proj", "v_proj"):
                    folded[p + f"self_attn.{n}.bias"] = \
                        np.asarray(W[p + f"self_attn.{n}.bias"], np.float32) + \
                        np.asarray(W[p + f"self_attn.{n}.weight"], np.float32) @ \
                        np.asarray(W[p + "layer_norm1.bias"], np.float32)
                folded[p + "mlp.fc1.bias"] = \
                    np.asarray(W[p + "mlp.fc1.bias"], np.float32) + \
                    np.asarray(W[p + "mlp.fc1.weight"], np.float32) @ \
                    np.asarray(W[p + "layer_norm2.bias"], np.float32)

        def vec(name, st, a):
            """An fp32 vector's placed bytes: the tower's fc1 bias zero-padded to the MLP's
            chunk (its rows'), the rest verbatim."""
            if st == "tower" and name.endswith("mlp.fc1.bias"):
                v = np.zeros(self.tF, np.float32)
                v[:a.shape[0]] = a
                return v
            return a

        for name, shape, st, kp, sizes, (da, sa), n in self.tensors:
            if name in folded:
                put(da, F.ftz(vec(name, st, folded[name])))
                continue
            a = np.asarray(W[name], np.float32)
            if len(shape) == 2:
                m = np.zeros((n, kp), np.float32)               # (the K and fc1's rows padded)
                m[:shape[0], :shape[1]] = a.reshape(shape[0], shape[1])
                q, sc = Q.quantize_mxu(m, self.wformat, D)
                put(da, q)
                put(sa, sc)
            else:
                put(da, F.ftz(vec(name, st, a)))
        return img

    def descriptors(self) -> SimpleNamespace:
        """The kernels' views: `q(name)` / `t(name)` (a placed matrix as QTensor.weight, an
        fp32 one as Tensor), `text_layer(li)` and `expert_layer(e)` (their weights, norms and
        the shared K/V), `wrap` (the suffix's and the readout's projections, the time mlp,
        the last norm's dense) and the I/O areas as Tensors (`io`)."""
        D, fmt = self.cfg.D, self.wformat
        placed = {t[0]: t for t in self.tensors}

        def q(name):
            _, shape, st, kp, sizes, (da, sa), n = placed[name]
            return QTensor.weight(da, sa, n, kp, fmt, D)

        def t(name):
            _, shape, st, kp, sizes, (da, _sa), n = placed[name]
            return DevTensor(Affine(da), (n,), (1,))

        def stack(prefix):
            return SimpleNamespace(
                g_in=t(prefix + "input_layernorm.weight"),
                g_post=t(prefix + "post_attention_layernorm.weight"),
                wq=q(prefix + "self_attn.q_proj.weight"), wk=q(prefix + "self_attn.k_proj.weight"),
                wv=q(prefix + "self_attn.v_proj.weight"), wo=q(prefix + "self_attn.o_proj.weight"),
                wg=q(prefix + "mlp.gate_proj.weight"), wu=q(prefix + "mlp.up_proj.weight"),
                wd=q(prefix + "mlp.down_proj.weight"))

        def text_layer(li):
            ns = stack(f"{TEXT}layers.{li}.")
            ns.kv, ns.kvs = self.kv[li], [self.kv[li]]    # (qwen3's op layouts: one cache)
            return ns

        def expert_layer(e):
            p = f"{EXPERT}layers.{e}."
            ns = SimpleNamespace(
                dense_in=(q(p + "input_layernorm.dense.weight"),
                          t(p + "input_layernorm.dense.bias")),
                dense_post=(q(p + "post_attention_layernorm.dense.weight"),
                            t(p + "post_attention_layernorm.dense.bias")),
                wq=q(p + "self_attn.q_proj.weight"), wk=q(p + "self_attn.k_proj.weight"),
                wv=q(p + "self_attn.v_proj.weight"), wo=q(p + "self_attn.o_proj.weight"),
                wg=q(p + "mlp.gate_proj.weight"), wu=q(p + "mlp.up_proj.weight"),
                wd=q(p + "mlp.down_proj.weight"))
            ns.kv, ns.kvs = self.kv[e], [self.kv[e]]      # (the PaliGemma layer's cache)
            return ns

        s, mc = self.spec, self.cfg.MCOLS
        ng, nb = -(-self.rows // self.qg), -(-self.cap // ATTN_BLOCK)
        sg = -(-s.chunk // mc)
        shapes = {"prefix": (self.rows, self.hp), "rope": (self.rows, s.head),
                  "mask": (ng * nb * self.qg, ATTN_BLOCK + 1),
                  "smask": (sg * nb * mc, ATTN_BLOCK + 1),
                  "srope": (s.chunk, s.head), "chunk": (s.chunk, self.he),
                  "time": (1, self.he), "cond": (1, self.he), "x_t": (s.chunk, self.ha),
                  "act": (s.chunk, s.action_dim)}
        io = {k: _tdesc(v, shapes.get(k, (self.rows, self.spec.hidden)))
              for k, v in self.io.items() if k != "kv_tower"}
        return SimpleNamespace(q=q, t=t, text_layer=text_layer, expert_layer=expert_layer,
                               spec=self.spec, cfg=self.cfg, io=io, kv=self.kv)


class Vision:
    """The SigLIP tower's and the projector's runs on the card (kernels/vit.py's phases, as
    SmolVLA's Vision runs its tower -- without its windows, merger and shuffle: PaliGemma's
    tower is a full bidirectional attention over the 224x224 crop's 256 patches and its
    connector is one biased projection, no regroup). The Image's areas hold the work: P the
    host's patch rows (the window order (c, kh, kw), K-padded), E the position table's rows
    (raster order -- SigLIP's learned table, no NaViT bucketization), X the residual, the
    heads' Q and the outputs O, the KV scratch, img the projector's output. encode returns
    the projector's rows unscaled (pi0.5 scales only the language tokens', the host's)."""

    def __init__(self, im: Image):
        if im.vision is None:
            raise ValueError("the image has no vision side (Image's vision)")
        if im.npatch % im.cfg.D:
            raise ValueError(f"the tower's crop area holds {im.npatch} patches: its KV "
                             f"scratch's V^T row stride (the MM's rs) must be a whole D block")
        self.im, self.vs = im, im.vision
        F = im.tF                          # the tower's MLP width, row-padded to the chunk
        self.chunk = 256 if F % 256 == 0 else F
        if F % self.chunk or self.chunk % im.cfg.D:
            raise ValueError(f"the tower's MLP width {F} has no card chunk (256 or F, a "
                             f"multiple of D {im.cfg.D})")
        self.dp, self.npatch = im.dp, im.npatch
        self._prog = {}

    # ---- the kernels' views
    def descriptors(self):
        """The phases' `v`: the work area, the embedding's weights, the post norm."""
        from ..kernels.vit import VitKV
        im, vs, D = self.im, self.vs, self.im.cfg.D
        n, dp, d = self.npatch, self.dp, vs.head
        io, dsc = im.io, im.descriptors()
        return SimpleNamespace(
            C=vs.hidden, heads=vs.heads, dp=dp, dv=d,
            P=_tdesc(io["P"], (n, im.kp)), E=_tdesc(io["E"], (n, vs.hidden)),
            X=_tdesc(io["X"], (n, vs.hidden)),
            Q=[_tdesc(io["Q"] + h * n * dp * 4, (n, dp)) for h in range(vs.heads)],
            O=_tdesc(io["O"], (n, vs.hidden)),
            kv=VitKV(im.io["kv_tower"], n, dp, D, 1, 0, dv=d),
            emb=SimpleNamespace(
                wp=dsc.q(TOWER + "embeddings.patch_embedding.weight"),
                bp=dsc.t(TOWER + "embeddings.patch_embedding.bias")),
            post=(dsc.t(TOWER + "post_layernorm.weight"),
                  dsc.t(TOWER + "post_layernorm.bias")))

    def layer(self, li):
        """Encoder layer li's weights (its LayerNorm biases folded into the linears' at the
        Image's build)."""
        dsc = self.im.descriptors()
        p = TOWER + f"encoder.layers.{li}."
        return SimpleNamespace(
            ln1w=dsc.t(p + "layer_norm1.weight"), ln2w=dsc.t(p + "layer_norm2.weight"),
            bq=dsc.t(p + "self_attn.q_proj.bias"), bk=dsc.t(p + "self_attn.k_proj.bias"),
            bv=dsc.t(p + "self_attn.v_proj.bias"), bo=dsc.t(p + "self_attn.out_proj.bias"),
            b1=dsc.t(p + "mlp.fc1.bias"), b2=dsc.t(p + "mlp.fc2.bias"),
            wq=dsc.q(p + "self_attn.q_proj.weight"), wk=dsc.q(p + "self_attn.k_proj.weight"),
            wv=dsc.q(p + "self_attn.v_proj.weight"), wo=dsc.q(p + "self_attn.out_proj.weight"),
            w1=dsc.q(p + "mlp.fc1.weight"), w2=dsc.q(p + "mlp.fc2.weight"))

    def programs(self, N: int, R: int | None = None, block: int = 256):
        """One crop of N patches: ({phase: (program, run_args)}, the runs in order). A
        program per phase and layer (the tower's attention is full over the crop: no
        windows)."""
        from ..kernels import vit as VK
        vs, cfg = self.vs, self.im.cfg
        # 8 rows a group, not the ACT RAM's 16: SigLIP's C 1152 makes the layer's tiles
        # (the KV scratch's six [R, dp] and the residual's [R, C], twice over the
        # layernorm_q's in-place subtract) exceed TMEM at R = 16
        R = R or min(8, cfg.act_rows)
        eps, sc = vs.ln_eps, 1.0 / math.log(2.0) / math.sqrt(vs.head)
        v = self.descriptors()
        dsc = self.im.descriptors()

        def tr(kernel, **kw):
            b = kernel.trace(cfg, 0, {"v": v, **kw})
            return [b.finish()], list(b.run_args)      # (one program a slice, its run args)

        P = {"embed": tr(VK.vit_embed, N=N, R=R)}
        runs = [("embed", {})]
        for i in range(vs.layers):
            lw = self.layer(i)
            P[f"q{i}"] = tr(VK.vit_qkv, lw=lw, src=v.X, N=N, R=R, eps=eps)
            P[f"a{i}"] = tr(VK.vit_attend, N=N, scale=sc, block=block)
            P[f"o{i}"] = tr(VK.vit_out_mlp, lw=lw, dst=v.X, N=N, R=R, eps=eps,
                            chunk=self.chunk, post=v.post if i == vs.layers - 1 else None)
            runs += [(f"q{i}", {}), (f"a{i}", {}), (f"o{i}", {})]
        P["project"] = tr(VK.vit_project, w=dsc.q(PROJ + "linear.weight"),
                          b=dsc.t(PROJ + "linear.bias"),
                          src=_tdesc(self.im.io["X"], (N, vs.hidden)),
                          dst=_tdesc(self.im.io["img"], (N, self.im.spec.hidden)),
                          N=N, R=R, C=vs.hidden)
        runs += [("project", {})]          # (no shuffle: the projector reads X as it is)
        return P, runs

    def host_rows(self, P) -> tuple:
        """The crop's patch rows (the window order (c, kh, kw)), K-padded, and the position
        table's rows in raster order (SigLIP's: the whole 256, no bucketization)."""
        im = self.im
        p = np.zeros((P.shape[0], im.kp), np.float32)
        p[:, :P.shape[1]] = P
        pos = im.W[TOWER + "embeddings.position_embedding.weight"]
        return p, np.asarray(pos[:P.shape[0]], np.float32)

    def encode(self, backend, P, size) -> np.ndarray:
        """One crop through the tower and the projector on `backend`: P its patch rows
        [h w, 3 p^2] in the window order, size its (h, w) in patches (the policy's is a
        square). Returns the projector's rows [h w, hidden]."""
        vs = self.vs
        h, w = size
        N = h * w
        if N > self.npatch:
            raise ValueError(f"a crop of {N} patches: the image's work area holds "
                             f"{self.npatch}")
        progs = self._prog.get(N)
        if progs is None:
            progs = self._prog[N] = self.programs(N)
        P_, runs = progs
        p, e = self.host_rows(P)
        s = 0
        backend.write(s, self.im.io["P"], p)
        backend.write(s, self.im.io["E"], e)
        for name, vals in runs:
            prog, ra = P_[name]
            _run(backend, prog, ra, vals)
        return backend.read(s, self.im.io["img"], 4 * N * self.im.spec.hidden) \
            .view(np.float32).reshape(N, self.im.spec.hidden)


class Prefix:
    """The host's composition of the prefix run's card inputs (embed_prefix's rows and the
    attention's masks), written to the Image's areas: the prefix's rows (the cameras'
    projector rows -- pi0.5 scales no image row -- then the language tokens' tied-embedding
    rows times sqrt(hidden), the host's gather), their pads, kinds and positions, the RoPE
    rows (lerobot's wavelength 10000 at the positions -- the padded rows repeat the last real
    one's, as the reference's cumsum does), and the additive mask tiles the card's attention
    adds to its scores (kernels/attention.py's Additive: -0 where the key counts, -inf where
    not; a tile is MCOLS query rows x ATTN_BLOCK key entries + its pad word, the query groups
    and key blocks in order). One batch item a compose (the policy's batch runs compose
    each). The tiles' query rows past the row count are all -inf (never queried); the keys
    past it are masked in every tile.

    The expert's inputs come with them: the suffix's mask tiles (its chunk rows see the
    prefix's pads and their own rows -- every suffix row every valid prefix row, the chunk
    bidirectional among itself) and the suffix's RoPE rows (the positions after the
    prefix's, P + r: the expert's q and k share them)."""

    def __init__(self, im: Image):
        self.im = im

    def compose(self, backend, W: dict, lang_tokens, lang_pad, images) -> tuple:
        """The reference's embed_prefix inputs: `lang_tokens` [1, lang_len], `lang_pad`
        [1, lang_len] (True where the token counts), `images` the cameras' projector rows
        [1, npatch, hidden] (Vision.encode's, unscaled; their masks all true -- the policy
        never masks images, the empty slot's -1 pixels included). The card runs one sequence
        a compose, so the first batch item's rows are written to the Image's prefix, rope,
        mask and smask areas on `backend` (slice 0). Returns (L, pad, att, pos) -- the row
        count, the pads, the kinds and the positions (the reference's, and the kernel run's).
        """
        s, im, cfg = self.im.spec, self.im, self.im.cfg
        f32 = np.float32
        L = sum(x.shape[1] for x in images) + s.lang_len
        # the card's rows are the projections' K: hidden padded to whole chunks (zero beyond)
        rows = np.zeros((L, im.hp), f32)
        pad = np.zeros(L, bool)
        att = np.zeros(L, np.int64)
        at = 0
        for x in images:                      # (pi0.5's embed_prefix scales no image row)
            n = x.shape[1]
            rows[at:at + n, :s.hidden] = x[0]
            pad[at:at + n] = True
            at += n
        lang = embed_table(W)[np.asarray(lang_tokens, np.int64)]
        rows[at:at + s.lang_len, :s.hidden] = lang[0] * f32(math.sqrt(s.hidden))
        pad[at:at + s.lang_len] = np.asarray(lang_pad, bool)[0]
        att[at:at + s.lang_len] = 0
        at += s.lang_len
        pos = np.cumsum(pad.astype(np.int64)) - 1

        # the RoPE rows (lerobot's apply_rope: the pairs (2i, 2i + d/2), wavelength 10000)
        d2 = s.head // 2
        timescale = ROPE_WAVELENGTH ** ((2.0 / s.head) * np.arange(d2, dtype=np.float64))

        def rope_rows(positions):
            rad = np.asarray(positions, np.float64)[:, None] / timescale[None, :]
            return np.concatenate([np.cos(rad), np.sin(rad)], axis=1).astype(f32)

        rope = rope_rows(pos)

        # the additive mask tiles: -0 where the key counts, -inf where not (Additive's).
        # The area holds the query groups of qg rows x the cache's key blocks of ATTN_BLOCK
        # (tile (g, b) at mask + (g * nb + b) * qg * (ATTN_BLOCK + 1)); the groups and blocks
        # past the row count stay -inf (never queried, no keys).
        m2 = make_att_2d_masks(pad[None], att[None])[0]          # [L, L] bool
        qg, nb = im.qg, -(-im.cap // ATTN_BLOCK)
        ng = -(-im.rows // qg)
        tiles = np.full((ng, nb, qg, ATTN_BLOCK + 1), np.float32(-np.inf), f32)
        for g in range(-(-L // qg)):
            for r in range(qg):
                i = g * qg + r
                if i < L:
                    for b in range(nb):                      # the key block's own entries
                        lo, hi = b * ATTN_BLOCK, min(L, (b + 1) * ATTN_BLOCK)
                        if hi > lo:
                            tiles[g, b, r, :hi - lo] = np.where(m2[i, lo:hi], -0.0,
                                                                 np.float32(-np.inf))
        tiles[..., ATTN_BLOCK] = 0.0                     # (the tiles' pad word)

        # the suffix's mask tiles: its rows see the prefix's pads and the chunk's rows up to
        # their own (bidirectional among themselves), and the suffix's RoPE rows at the
        # positions after the prefix's (P + r, the reference's prefix offsets + arange).
        P, ch = int(pad.sum()), s.chunk
        mc = cfg.MCOLS                      # (the suffix's groups stay the MXU's columns)
        keep = np.zeros((ch, L + ch), bool)
        keep[:, :L] = pad[None, :]
        keep[:, L:] = np.arange(ch)[None, :] <= np.arange(ch)[:, None]
        sm = np.full((-(-ch // mc), nb, mc, ATTN_BLOCK + 1), np.float32(-np.inf), f32)
        for g in range(-(-ch // mc)):
            for i in range(mc):
                r = g * mc + i
                if r < ch:
                    for b in range(nb):
                        lo, hi = b * ATTN_BLOCK, min(L + ch, (b + 1) * ATTN_BLOCK)
                        if hi > lo:
                            sm[g, b, i, :hi - lo] = np.where(keep[r, lo:hi], -0.0,
                                                              np.float32(-np.inf))
        sm[..., ATTN_BLOCK] = 0.0

        backend.write(0, im.io["prefix"], rows)
        backend.write(0, im.io["rope"], rope)
        backend.write(0, im.io["mask"], tiles.reshape(-1))
        backend.write(0, im.io["smask"], sm.reshape(-1))
        backend.write(0, im.io["srope"], rope_rows(P + np.arange(ch)))
        return L, pad, att, pos


# ---- the card's runs ------------------------------------------------------------------

def _gemma_norm(x, g, eps: float, width: int):
    """The QACT operand of Gemma's RMSNorm(x) * (1 + w): the gain tile g is the checkpoint's
    `1 + w` (the kernel adds its 1), the norm over the first `width` columns -- the pad
    columns are 0 -- as SmolVLA's `_prefix_norm`."""
    return _prefix_norm(x, g, eps, width)


def _ada_norm(x, scale, shift, eps: float, width: int):
    """The QACT operand of PiGemma's adaRMS: the rows' plain RMS normalization (over the
    first `width` columns, the pads 0), times `(1 + scale)` plus `shift` -- the modulation
    is one row a step, broadcast over the chunk's rows -- then quantized. The shift cannot
    fold into the QACT's column scales (they are multiplicative), so the fp32 tile carries
    it before the quantization."""
    r = ol.rsqrt(ol.sumsq(x[:, :width]) * (1.0 / width) + eps)
    y = x * r[:, None]
    y[:, :width].set(y[:, :width] * (1.0 + scale)[None, :] + shift[None, :])
    return ol.quantize(y, free=True)


def _mod(m):
    """The adaRMS `dense`'s [1, 3E] row as its (scale, shift, gate) thirds (1-D tiles: the
    VOPs' broadcasts)."""
    E = m.cols // 3
    return m[0, :E], m[0, E:2 * E], m[0, 2 * E:]


def _prefix_blocks(v, r0, L: int):
    """A mask group's attention span: the prefix's L keys in blocks of ATTN_BLOCK, each with
    the group's additive tile (Prefix.compose's: the group of qg query rows' mask rows,
    -0/-inf). A block's length is whole D blocks (the MM's K), ending at the cache's cap;
    the keys past L are all -inf in the tiles and weigh nothing. (SmolVLA's
    `_prefix_blocks` with the prefix's query group qg for its MCOLS.)"""
    im, cap, B = v.im, v.im.cap, v.block
    D, qg = im.cfg.D, im.qg
    nb = -(-cap // B)
    g = Affine.of(r0).div_exact(qg)               # the mask group's index
    used = -(-L // B)
    items = []
    for b in range(used):
        t0 = b * B
        n = min(B, cap - t0)
        if b == used - 1:                          # (the last block's keys)
            n = min(n, -(-(L - t0) // D) * D)
        addr = Affine.of(v.mask.base) + (g * nb + b) * (qg * (B + 1) * 4)
        items.append((t0, n, Additive(addr, B)))
    return Blocks(items)


@ol.jit
def prefix_kv(v, lw, L: int):
    """The prefix stack's K/V pass of one layer: every row's K (RoPE'd at the host's rows)
    and V appended to the layer's cache, a mask group of qg rows at a time. The whole
    cache fills before any row attends (the prefix's attention reads every key its mask
    keeps, the tiles' -inf the rest)."""
    s, im = v.spec, v.im
    d, eps = s.head, s.eps
    g_in = ol.load(lw.g_in) + 1                     # (Gemma's gain: 1 + w)

    def body(r0, n):
        x = ol.load(v.prefix[r0:r0 + n, :])
        xs = _gemma_norm(x, g_in, eps, v.H)
        k = ol.dot(xs, lw.wk)                      # [n, kv_heads*d]
        vv = ol.dot(xs, lw.wv)
        del xs
        c, sn = _area_rope(v.rope, r0, n)
        for j in range(s.kv_heads):
            kj = _rope_rows_padded(k[:, j * d:(j + 1) * d], c, sn)
            vj = _padded(vv[:, j * d:(j + 1) * d])
            vit_append(lw.kv, j, r0, kj, vj)
            del kj, vj
    row_groups(L, im.qg, body)


@ol.jit
def prefix_layer(v, lw, L: int):
    """The prefix stack's layer: q at the host's RoPE rows, the attention over the layer's
    whole cache (the prefix-LM mask's additive tiles), o_proj into the residual, then the
    GeGLU MLP -- a mask group at a time, the residual read from and written back to the
    prefix area (a group's rows are its own: the groups do not overlap)."""
    s, im = v.spec, v.im
    d, H, eps = s.head, v.H, s.eps
    g_in = ol.load(lw.g_in) + 1
    g_post = ol.load(lw.g_post) + 1

    def body(r0, n):
        # the residual spills: a 2048-wide stack's tiles (the residual, the queries, the
        # attention's and the o_proj's outputs) do not fit TMEM a group together, so the
        # attention's half stores its rows back to the prefix area (their DRAM home) and the
        # MLP's half reloads them -- one round trip a layer a group, nothing against the
        # weights' stream
        x = ol.load(v.prefix[r0:r0 + n, :])
        xs = _gemma_norm(x, g_in, eps, H)
        q = ol.dot(xs, lw.wq)                      # [n, heads*d]
        del xs
        c, sn = _area_rope(v.rope, r0, n)
        o = _attend_group(lw, q, c, sn, _prefix_blocks(v, r0, L), v, n)
        del q, c, sn
        y = ol.dot(ol.quantize(_pad_cols(o, lw.wo.shape[1]), free=True), lw.wo)
        del o
        x[:, :H].set(x[:, :H] + y)
        del y
        ol.store(v.prefix[r0:r0 + n, :], x)
        del x
        x = ol.load(v.prefix[r0:r0 + n, :])
        y2 = swiglu_down(_gemma_norm(x, g_post, eps, H), lw.wg, lw.wu, lw.wd, chunk=v.mlc,
                         act=gelu_tanh)
        x[:, :H].set(x[:, :H] + y2)
        del y2
        ol.store(v.prefix[r0:r0 + n, :], x)
    row_groups(L, im.qg, body)


class TextStack:
    """The text stack's prefix run on the card (PalIGemma's gemma_2b: Gemma's RMSNorm
    `x * (1 + w)`, the GeGLU MLP, the 8:1 GQA): the host's prefix rows (Prefix.compose)
    through the spec's layers, each layer's K/V pass before its rows' attention (the whole
    cache fills first -- every row reads every key its mask keeps). The residual rows stay
    in the prefix area between layers. What the expert reads is the cache (the final norm
    and the tied head are not this stage's: the host gathers the language rows, and no
    token is predicted). A run needs the cache's cap a whole D block multiple and
    `L <= cap`."""

    def __init__(self, im: Image):
        self.im = im
        self._prog = {}

    def check(self, L: int) -> None:
        cap, D = self.im.cap, self.im.cfg.D
        if cap % D:
            raise ValueError(f"the text stack's cache cap {cap} is not a multiple of D {D}")
        if L > self.im.rows:
            raise ValueError(f"the prefix's {L} rows exceed the image's {self.im.rows}")
        if L > cap:
            raise ValueError(f"the prefix's {L} rows exceed the cache's {cap}")

    def descriptors(self) -> SimpleNamespace:
        """The phases' `v`: the prefix's rows, RoPE rows and mask tiles, the widths."""
        s, im, qg = self.im.spec, self.im, self.im.qg
        B = ATTN_BLOCK
        ng, nb = -(-im.rows // qg), -(-im.cap // B)
        F = s.intermediate
        # the wide MLP's chunks: swiglu_down's pipelining holds four activation tiles a
        # chunk in flight, so a 2048-wide stack's tiles shrink to 512 columns (its weights
        # stream the same once a group) as a hardware loop
        mlc = 512 if F > 2048 and F % 512 == 0 else None
        return SimpleNamespace(
            spec=s, im=im, H=s.hidden, hp=im.hp, block=B, qg=qg, mlc=mlc,
            prefix=_tdesc(im.io["prefix"], (im.rows, im.hp)),
            rope=_tdesc(im.io["rope"], (im.rows, s.head)),
            mask=_tdesc(im.io["mask"], (ng * nb * qg, B + 1)))

    def programs(self, L: int):
        """({name: (programs, run_args)}, the runs in order): a K/V and a layer run for each
        of the spec's layers."""
        self.check(L)
        v, dsc = self.descriptors(), self.im.descriptors()
        P, runs = {}, []
        for li in range(self.im.spec.layers):
            lw = dsc.text_layer(li)
            for kind, kern in (("kv", prefix_kv), ("a", prefix_layer)):
                b = kern.trace(self.im.cfg, 0, {"v": v, "lw": lw, "L": L})
                name = f"{kind}{li}"
                P[name] = ([b.finish()], list(b.run_args))
                runs.append((name, {}))
        return P, runs

    def run(self, backend, L: int) -> None:
        """The prefix's rows through every layer on `backend` (one slice), the K/V caches
        filled as `Reference.prefix` fills them."""
        progs = self._prog.get(L)
        if progs is None:
            progs = self._prog[L] = self.programs(L)
        P, runs = progs
        for name, vals in runs:
            prog, ra = P[name]
            _run(backend, prog, ra, vals)


# ---- the expert's denoising -----------------------------------------------------------

@ol.jit
def suffix_embed(v, lw, L: int):
    """The chunk's rows from the flow's x (action_in_proj with its bias -- the state is a
    language token, there is no state row) and the step's condition: the raw time row
    through the two time_mlps, silu each (pi0.5's condition is *not* added to the rows, it
    modulates them), stored to v.cond for the layers' adaRMS."""
    s, im = v.spec, v.im
    E, he, mc = s.expert_hidden, im.he, im.cfg.MCOLS
    tin = ol.load(v.time)                  # [1, he]: the raw row, zeros past E (the mlp's K)
    b_in, b_mi, b_mo = ol.load(lw.action_in_b), ol.load(lw.mlp_in_b), ol.load(lw.mlp_out_b)

    def body(r0, n):
        a = ol.dot(ol.quantize(ol.load(v.x_t[r0:r0 + n, :]), free=True), lw.action_in)
        ol.store(v.chunk[r0:r0 + n, :], _pad_cols(a + b_in[None, :], he))
    row_groups(s.chunk, mc, body)
    t = ol.quantize(tin, free=True)
    h = _pad_cols(_silu(ol.dot(t, lw.mlp_in) + b_mi[None, :]), he)
    ol.store(v.cond, _pad_cols(_silu(ol.dot(ol.quantize(h, free=True), lw.mlp_out)
                                     + b_mo[None, :]), he))


@ol.jit
def expert_layer(v, lw, L: int):
    """One expert layer over the chunk's rows: the adaRMS modulation (the condition's own
    `dense`, on the card: one row, its scale/shift/gate broadcast over the 50 rows), q/k/v
    at the suffix's positions (K and V appended to the shared cache after the prefix's
    rows), the attention over the prefix's and the chunk's rows (the suffix mask's tiles),
    the gated residual, the GeGLU MLP and its gate."""
    s, im = v.spec, v.im
    d, E, eps, mc = s.head, s.expert_hidden, s.eps, im.cfg.MCOLS
    cond = ol.load(v.cond)
    si, shi, gi = _mod(ol.dot(ol.quantize(cond, free=True), lw.dense_in[0])
                       + ol.load(lw.dense_in[1])[None, :])
    sp, shp, gp = _mod(ol.dot(ol.quantize(cond, free=True), lw.dense_post[0])
                       + ol.load(lw.dense_post[1])[None, :])

    def body(r0, n):
        # the residual spills like the prefix's: the queries' tile ([n, heads*head] = 2048
        # columns) and the normed rows do not fit TMEM with it, so the attention's half
        # stores the rows back to the chunk area (their DRAM home) and the MLP's reloads
        x = ol.load(v.chunk[r0:r0 + n, :])
        h = _ada_norm(x, si, shi, eps, E)
        q = ol.dot(h, lw.wq)                      # [n, heads*d] (first: the widest tile,
        k = ol.dot(h, lw.wk)                      # while the heap still is contiguous)
        vv = ol.dot(h, lw.wv)
        del h
        c, sn = _area_rope(v.srope, r0, n)
        for j in range(s.kv_heads):
            kj = _rope_rows_padded(k[:, j * d:(j + 1) * d], c, sn)
            vj = _padded(vv[:, j * d:(j + 1) * d])
            vit_append(lw.kv, j, L + r0, kj, vj)
            del kj, vj
        del k, vv
        ol.store(v.chunk[r0:r0 + n, :], x)
        del x
        o = _attend_group(lw, q, c, sn, _suffix_blocks(v, r0, L + s.chunk, False), v, n)
        del q, c, sn
        y = ol.dot(ol.quantize(_pad_cols(o, lw.wo.shape[1]), free=True), lw.wo)
        del o
        x = ol.load(v.chunk[r0:r0 + n, :])
        x[:, :E].set(x[:, :E] + y * gi[None, :])
        del y
        y2 = swiglu_down(_ada_norm(x, sp, shp, eps, E), lw.wg, lw.wu, lw.wd, act=gelu_tanh)
        x[:, :E].set(x[:, :E] + y2 * gp[None, :])
        del y2
        ol.store(v.chunk[r0:r0 + n, :], x)
    row_groups(s.chunk, mc, body)


@ol.jit
def expert_head(v, lw, L: int):
    """The chunk's rows through the expert's last norm (its dense's scale and shift; the
    gate unused) and action_out_proj (the flow's velocity v_t, stored to v.act) and the
    Euler update x_t += dt * v_t."""
    s, im = v.spec, v.im
    E, A, mc, dt = s.expert_hidden, s.action_dim, im.cfg.MCOLS, -1.0 / s.steps
    cond = ol.load(v.cond)
    m = ol.dot(ol.quantize(cond, free=True), lw.norm_dense[0]) \
        + ol.load(lw.norm_dense[1])[None, :]
    scale, shift = m[0, :E], m[0, E:2 * E]
    b_out = ol.load(lw.action_out_b)

    def body(r0, n):
        x = ol.load(v.chunk[r0:r0 + n, :])
        h = _ada_norm(x, scale, shift, s.eps, E)
        y = ol.dot(h, lw.action_out) + b_out[None, :]   # [n, A]
        ol.store(v.act[r0:r0 + n, :], y)
        xt = ol.load(v.x_t[r0:r0 + n, :])
        xt[:, :A].set(xt[:, :A] + y * dt)
        ol.store(v.x_t[r0:r0 + n, :], xt)
    row_groups(s.chunk, mc, body)


class Expert:
    """The action expert's denoising on the card (`Reference.denoise_step`): the chunk's
    rows from the flow's x and the card's condition (suffix_embed), the spec's layers over
    the shared cache -- every layer appends its chunk's K/V after the prefix's rows and
    attends both, the suffix mask's tiles (there are no cross layers: the expert reads the
    PaliGemma stack's K/V directly) -- then the last norm's dense, action_out_proj and the
    Euler update. `sample` runs the flow's steps (`euler`: t from 1 down by 1/steps) and
    returns the chunk."""

    def __init__(self, im: Image):
        self.im = im
        self._prog = {}

    def check(self, L: int) -> None:
        s, im = self.im.spec, self.im
        if s.chunk > im.rows:
            raise ValueError(f"the chunk's {s.chunk} rows exceed the image's {im.rows}")
        if L + s.chunk > im.cap:
            raise ValueError(f"the prefix's {L} rows and the chunk's {s.chunk} exceed the "
                             f"cache's {im.cap}")

    def descriptors(self) -> SimpleNamespace:
        """The phases' `v`: the chunk's rows, the flow's x and actions, the time and
        condition rows, the suffix's mask tiles and RoPE rows."""
        s, im, mc = self.im.spec, self.im, self.im.cfg.MCOLS
        B, nb = ATTN_BLOCK, -(-self.im.cap // ATTN_BLOCK)
        sg = -(-s.chunk // mc)
        return SimpleNamespace(
            spec=s, im=im, he=im.he, ha=im.ha, block=B,
            x_t=_tdesc(im.io["x_t"], (s.chunk, im.ha)),
            chunk=_tdesc(im.io["chunk"], (s.chunk, im.he)),
            time=_tdesc(im.io["time"], (1, im.he)),
            cond=_tdesc(im.io["cond"], (1, im.he)),
            act=_tdesc(im.io["act"], (s.chunk, s.action_dim)),
            srope=_tdesc(im.io["srope"], (s.chunk, s.head)),
            smask=_tdesc(im.io["smask"], (sg * nb * mc, B + 1)))

    def _wrap(self):
        """The wrapper's projections (the suffix's and the readout's) and the last norm's
        dense."""
        q, t = self.im.descriptors().q, self.im.descriptors().t
        return SimpleNamespace(action_in=q("action_in_proj.weight"),
                               action_in_b=t("action_in_proj.bias"),
                               mlp_in=q("time_mlp_in.weight"), mlp_in_b=t("time_mlp_in.bias"),
                               mlp_out=q("time_mlp_out.weight"),
                               mlp_out_b=t("time_mlp_out.bias"),
                               action_out=q("action_out_proj.weight"),
                               action_out_b=t("action_out_proj.bias"),
                               norm_dense=(q(f"{EXPERT}norm.dense.weight"),
                                           t(f"{EXPERT}norm.dense.bias")))

    def _layer(self, e: int):
        """The expert's layer e's weights and the shared cache (the PaliGemma layer's)."""
        return self.im.descriptors().expert_layer(e)

    def programs(self, L: int):
        """({name: (programs, run_args)}, the runs in order): the suffix's embedding, the
        spec's layers, the readout and the Euler update."""
        self.check(L)
        v, wrap, s = self.descriptors(), self._wrap(), self.im.spec
        steps = [("embed", suffix_embed, wrap)]
        steps += [(f"e{e}", expert_layer, self._layer(e)) for e in range(s.expert_layers)]
        steps.append(("head", expert_head, wrap))
        P, runs = {}, []
        for name, kern, lw in steps:
            b = kern.trace(self.im.cfg, 0, {"v": v, "lw": lw, "L": L})
            P[name] = ([b.finish()], list(b.run_args))
            runs.append(name)
        return P, runs

    def write_time(self, backend, time) -> None:
        """The step's raw time row (lerobot's sinusoidal embedding, the host's: the card has
        no sin/cos) into the time area, zeros to the padded width."""
        s = self.im.spec
        row = np.zeros(self.im.he, np.float32)
        row[:s.expert_hidden] = time_embedding(np.asarray([time], np.float64),
                                               s.expert_hidden, s.min_period,
                                               s.max_period)[0, 0]
        backend.write(0, self.im.io["time"], row)

    def denoise(self, backend, L: int, time) -> None:
        """One flow step's velocity (denoise_step): the time row, the suffix, every layer
        and the readout, which also takes x_t to x_t + dt * v."""
        progs = self._prog.get(L)
        if progs is None:
            progs = self._prog[L] = self.programs(L)
        P, runs = progs
        self.write_time(backend, time)
        for name in runs:
            prog, ra = P[name]
            _run(backend, prog, ra, {})

    def sample(self, backend, L: int, noise, steps: int | None = None) -> np.ndarray:
        """`sample_actions`: x_t from the noise at time 1 down to time 0 by `steps` Euler
        steps of dt = -1/steps (the reference's NOISE_AT_ONE), the final chunk [chunk,
        action_dim]."""
        s = self.im.spec
        steps = steps or s.steps
        x = np.zeros((s.chunk, self.im.ha), np.float32)
        x[:, :s.action_dim] = np.asarray(noise, np.float32).reshape(s.chunk, s.action_dim)
        backend.write(0, self.im.io["x_t"], x)
        dt = -1.0 / steps
        for k in range(steps):
            self.denoise(backend, L, np.float32(1.0 + k * dt))
        out = backend.read(0, self.im.io["x_t"], 4 * s.chunk * self.im.ha).view(np.float32)
        return out.reshape(s.chunk, self.im.ha)[:, :s.action_dim]


# ---- the policy ------------------------------------------------------------------------

class Policy:
    """The policy on the card: one observation in, a chunk of actions out (docs/smolvla.md
    7's structure) -- the host's preprocessing, the tower and projector per image slot
    (Vision.encode; the missing slots lerobot's -1 image), the prefix's composition and
    text stack, then the flow's `steps` Euler steps. The card runs one sequence an
    observation (the batch's first item), so everything the batch holds beyond it is the
    caller's. The language tokens (and their pads) and the images' pixels are the lerobot
    processor pipeline's (the tokenizer right-padded to 200, the state discretized into the
    prompt, ToFloatImage); the noise is the flow's x at time 1 (None: a fresh standard
    normal)."""

    def __init__(self, im: Image, backend, W: dict, resize: tuple = (224, 224), seed: int = 0):
        if im.vision is None:
            raise ValueError("the image has no vision side (Image's vision)")
        self.im, self.backend, self.W = im, backend, W
        self.resize, self.rng = tuple(resize), np.random.default_rng(seed)
        self.stack, self.expert, self.vision = TextStack(im), Expert(im), Vision(im)

    def actions(self, lang_tokens, lang_pad, images, noise=None, steps=None):
        """The observation: `lang_tokens` [1, lang_len], `lang_pad` [1, lang_len] (True where
        the token counts), `images` the observed cameras' pixel arrays ([c, h, w] uint8 or
        fp32 [0, 1]; the missing slots are lerobot's -1 image). Returns the chunk
        [chunk, action_dim]."""
        s, be = self.im.spec, self.backend
        vs = self.im.vision
        np_ = (self.resize[0] // vs.patch, self.resize[1] // vs.patch)
        slots = [self.camera(x) for x in images]
        while len(slots) < s.images:                     # (the missing slots: -1 pixels)
            slots.append((self.patch_rows(empty_image(self.resize)), np_))
        imgs = [self.vision.encode(be, *sl)[None] for sl in slots]
        L, pad, att, pos = Prefix(self.im).compose(be, self.W, lang_tokens, lang_pad, imgs)
        self.stack.run(be, L)
        if noise is None:
            noise = self.rng.standard_normal((s.chunk, s.action_dim)).astype(np.float32)
        return self.expert.sample(be, L, noise, steps)

    def camera(self, img) -> tuple:
        """One camera's pixels (uint8 or fp32 [0, 1], any size: pi0.5's centered padding to
        the resize target) to the tower's patch rows (the window order (c, kh, kw)) and its
        (h, w) in patches."""
        x = prepare_images([img], self.resize)[0]
        return self.patch_rows(x), (x.shape[-2] // self.im.vision.patch,
                                    x.shape[-1] // self.im.vision.patch)

    def patch_rows(self, x) -> np.ndarray:
        """The [c, h, w] SigLIP-range pixels to the window-order patch rows [h w, 3 p^2] (the
        reference's `embeddings`' transpose)."""
        vs = self.im.vision
        hp, wp = x.shape[-2] // vs.patch, x.shape[-1] // vs.patch
        return x.reshape(3, hp, vs.patch, wp, vs.patch).transpose(1, 3, 0, 2, 4) \
            .reshape(-1, 3 * vs.patch ** 2)


class _Counting:
    """A backend the engine's stats count: everything passes through, the runs' counters
    collected (the ISA simulator's instructions, the card's cycles)."""

    def __init__(self, backend):
        self.be, self.stats = backend, []

    def __getattr__(self, k):
        return getattr(self.be, k)

    def run(self, programs, args=None):
        st = self.be.run(programs, args=args)
        self.stats.append(st)
        return st

    def wait(self):
        st = self.be.wait()
        self.stats.append(st)
        return st


class PolicyEngine:
    """The policy's engine on a backend (the ISA simulator's or the board's): the image, the
    backend and the policy's drivers, the action queue and the runs' counters. The queue is
    lerobot's select_action: `n_action_steps` of a chunk's head an observation (the policy's
    default is its whole chunk, so an observation a chunk), the chunk re-run when the queue
    empties. The programs compile once -- the drivers cache them by the prefix's length and
    the crops' patch count, both fixed by the deployment (the resize target and the
    language's padding)."""

    def __init__(self, im: Image, backend, W: dict, resize: tuple = (224, 224),
                 n_action_steps: int | None = None, seed: int = 0):
        s = im.spec
        n = s.chunk if n_action_steps is None else n_action_steps
        if not 0 < n <= s.chunk:
            raise ValueError(f"n_action_steps {n}: 1 .. chunk_size {s.chunk}")
        self.im, self.be, self.W = im, backend, W
        self.n, self.counting = n, _Counting(backend)
        self.policy = Policy(im, self.counting, W, resize=resize, seed=seed)
        self.queue: list = []
        self.runs: list = []                  # (the programs a chunk's runs ran)
        self.seconds = 0.0

    def select_action(self, lang_tokens, lang_pad, images) -> np.ndarray:
        """One action of the observation (lerobot's select_action): the queue's head, the
        policy's runs (a whole chunk) when it is empty. Returns [action_dim]."""
        if not self.queue:
            self.queue = list(self._chunk(lang_tokens, lang_pad, images)[:self.n])
        return self.queue.pop(0)

    def predict_action_chunk(self, lang_tokens, lang_pad, images) -> np.ndarray:
        """The whole chunk (lerobot's predict_action_chunk), the queue refilled."""
        self.queue = list(self._chunk(lang_tokens, lang_pad, images))
        return np.asarray(self.queue)

    def _chunk(self, lang_tokens, lang_pad, images):
        """The policy's chunk, its runs counted (the engine's stats)."""
        import time
        t, before = time.time(), len(self.counting.stats)
        out = self.policy.actions(lang_tokens, lang_pad, images)
        self.seconds += time.time() - t
        self.runs.append(len(self.counting.stats) - before)
        return out
