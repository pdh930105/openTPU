"""SmolVLA on openTPU: the model's Spec and its numpy fp32 reference.

[lerobot SmolVLA](https://huggingface.co/papers/2506.01844) is a vision-language-action model:

- a SmolVLM2 VLM (this policy pairs `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`), the
  prefix: the images' embeddings through the connector, the language tokens' embeddings,
  then the state token;
- an action expert, a narrower copy of the VLM's text stack (`expert_width_multiplier` of
  the hidden size, as many layers as the VLM's used `num_vlm_layers` of the 32 the text
  config names -- lerobot truncates `text_model.layers[:num_vlm_layers]`), which denoises a
  chunk of `chunk_size` action steps with flow matching over the prefix's K/V cache;
- flow matching, lerobot's `NOISE_AT_ONE` convention: time 1 is the noise and t is
  integrated from 1.0 down to 0.0 by Euler's `x <- x + dt * v` of `dt = -1/num_steps`
  (`num_steps` 10, so the step k sits at time 1.0 + k * dt), which leaves the chunk at x_0.

This file holds what the checkpoint's exact math defines, as lerobot's
`src/lerobot/policies/smolvla` of revision f5df8413 (2026-10-31) defines it:

- the stack (`prefix`, `denoise_step`), which is lerobot's hand-rolled
  `SmolVLMWithExpertModel.forward`, not transformers' SmolVLM: every layer is an
  `input_layernorm`, then one attention over the concatenation of the stacks' tokens, then
  `o_proj` into the residual, then the `post_attention_layernorm` and the MLP. By
  `self_attn_every_n_layers` the layers alternate:

  - even layers self-attend: the expert's tokens join the prefix's tokens, every stack its
    own q/k/v weights. The prefix's (post-RoPE) K/V sit in a cache filled at the prefix
    prefill; the suffix's join for the one step, lerobot's `DynamicCache.update`, and its
    `crop(prefix_len)` throws them away at the step's end.
  - odd layers cross-attend: an expert query only, RoPE'ed at its positions re-zeroed
    (`expert_position_id - min` = 0 .. chunk-1), against the prefix's cached K/V
    re-projected through the expert's cross k/v projections. Those are their own matrices,
    [kv_heads * head, kv_heads * head], float32 in the checkpoint (the initially random
    Linear lerobot rebuilds for cross layers, the fine-tuning trained).

  Both stacks' RoPE is lerobot's `apply_rope`: the position's halves with a wavelength of
  10_000 -- not the SmolLM2 config's rope_theta -- and the suffix at the prefix's offset
  (`prefix_offsets + cumsum(suffix pads) - 1`).

  The scores' masks are lerobot's `make_att_2d_masks`: query i attends key j where pad[j]
  holds and the attention kinds' cumsum (1: causal boundary, 0: shared) does not decrease
  along the prefix. The kinds: the image and language tokens are 0, the state token is 1,
  the suffix's tokens are 1 each, so the image and the language cannot see the state; the
  prefix-LM's shape otherwise, and the suffix causal among itself. A masked score lerobot
  replaces with torch's float32 minimum (`-2.38e38`, Gemma's `big_neg`), then a float32
  softmax.

- the suffix (`embed_suffix`): one token per action step. The chunk's noisy actions through
  `action_in_proj`, the step's time as lerobot's sinusoidal table (the periods
  `min_period * (max_period / min_period) ^ linspace(0, 1, dim/2)` in float64, sin then
  cos), the two concatenated through `action_time_mlp_in` / silu / `action_time_mlp_out`.
- the prefix (`embed_prefix`) on the host: each image's rows (the vision stage's output)
  scaled by sqrt(hidden); the language tokens' embedding rows times sqrt(hidden); the
  state through `state_proj`, exactly one token, kind 1.
- the readout: the expert's final norm's last `chunk_size` rows through `action_out_proj`
  into `max_action_dim` columns.

Weights are float32 numpy. `Reference.from_hf` composes them as lerobot's loaders do: the
VLM's checkpoint first, then the policy's `model.*` keys over it (the wrapper's
`load_state_dict`), the expert's and the projections' from the policy's file alone. A
safetensors' bf16 tensor upcasts by its bits. The reading needs nothing beyond numpy: torch
and lerobot are the oracle's (tools/smolvla_hf.py runs them side by side).
"""
from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .. import fp32 as F
from .. import language as ol
from .. import quant as Q
from ..compiler import Affine, QTensor, Tensor as DevTensor, k_scale_bytes
from ..isasim import Config
from ..kernels.attention import Additive, Blocks, _attend_heads
from ..kernels.lib import silu as _silu        # (the reference's numpy silu is below)
from ..kernels.mlp import swiglu_down
from ..kernels.vit import VitKV, row_groups, vit_append
from .qwen3 import ATTN_BLOCK, ATTN_DEPTH, _Bump, _padded, _rope_rows_padded

BIG_NEG = np.float32(-2.3819763e38)       # lerobot's OPENPI_ATTENTION_MASK_VALUE (Gemma's big_neg)
ROPE_WAVELENGTH = np.float32(10_000.0)    # lerobot's apply_rope `max_wavelength`, not rope_theta

_BIT = {"BOOL": None, "U8": None, "I8": None, "U16": None, "I16": None, "U32": None,
        "I32": None, "I64": None, "U64": None, "F16": None, "BF16": "bf16", "F32": None,
        "F64": None}
_KIND = {"BOOL": np.bool_, "U8": np.uint8, "I8": np.int8, "U16": np.uint16, "I16": np.int16,
         "U32": np.uint32, "I32": np.int32, "I64": np.int64, "U64": np.uint64,
         "F16": np.float16, "BF16": "bf16", "F32": np.float32, "F64": np.float64}
# the checkpoints' first releases headered a numeric dtype code instead; none this code
# knows does, so they are refused with the file's own name
_NUMERIC = {0: "BOOL", 1: "U8", 2: "I8", 3: "U16", 4: "I16", 5: "U32", 6: "I32", 7: "F16",
            8: "BF16", 9: "F32", 10: "F64", 11: "I64", 12: "U64", 15: "U64"}


def _kind(dtype):
    """A safetensors file's dtype: the header's `F32`-style name string, or the first
    releases' numeric code -- the same kind which to read the bytes as."""
    if isinstance(dtype, str):
        if dtype not in _KIND:
            raise ValueError(f"an unsupported safetensors dtype: {dtype}")
        return _KIND[dtype]
    name = _NUMERIC.get(int(dtype))
    if name is None:
        raise ValueError(f"an unsupported safetensors dtype code: {dtype}")
    return _KIND[name]


def read_safetensors_headers(path) -> dict[str, tuple[tuple[int, ...], str, int]]:
    """A safetensors file's inventory, without the weights: the name's `shape` and the
    header's native dtype name ("F32", "BF16", ...) and its bytes. The placement plan reads
    every checkpoint's sizes from this (tools/smolvla_plan.py, Spec.placement)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return {name: (tuple(t["shape"]), t["dtype"], t["data_offsets"][1] - t["data_offsets"][0])
            for name, t in header.items() if not name.startswith("__")}


def hf_snapshot(name) -> Path:
    """A Hugging Face checkpoint's name ("org/model") to the hub cache's newest snapshot
    directory (`HF_HOME`/hub, the default cache otherwise) that holds a config.json."""
    import glob
    hub = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "hub"
    have = sorted(p for p in glob.glob(str(hub / f"models--{name.replace('/', '--')}/snapshots/*"))
                  if (Path(p) / "config.json").exists())
    if not have:
        raise ValueError(f"{name}: no cached snapshot with a config.json under {hub}")
    return Path(have[-1])


def read_safetensors(path) -> dict[str, np.ndarray]:
    """A safetensors file's tensors as float32 numpy arrays, the header read by hand (the
    format: an 8-byte LE length, the JSON header, then the data at its offsets). bf16
    upcasts by `<< 16` into a float32's bit pattern."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, t in header.items():
            if name.startswith("__"):
                continue
            kind = _kind(t["dtype"])
            a, b = t["data_offsets"]
            f.seek(base + a)
            if kind == "bf16":
                x = (np.frombuffer(f.read(b - a), np.uint16).astype(np.uint32) << 16).view(np.float32)
            elif kind is np.bool_:
                x = np.frombuffer(f.read(b - a), np.uint8).astype(np.float32)
            else:
                x = np.frombuffer(f.read(b - a), kind)
                if x.dtype != np.float32:
                    x = x.astype(np.float32)
            out[name] = x.reshape(t["shape"])
    return out


@dataclass
class Spec:
    """SmolVLA's shapes, as lerobot's SmolVLAConfig and the VLM's text config name them."""
    hidden: int                    # the VLM's text hidden_size (960)
    expert_hidden: int             # int(hidden * expert_width_multiplier) (720)
    intermediate: int              # the VLM's text intermediate_size (2560)
    expert_intermediate: int       # get_intermediate_size(expert_hidden) (2048)
    heads: int                     # text num_attention_heads (15)
    kv_heads: int                  # text num_key_value_heads (5)
    head: int                      # text head_dim, the expert's too (64)
    layers: int                    # num_vlm_layers, the text stack's used layers (16)
    expert_layers: int             # the expert's layers (num_expert_layers; 0: the VLM's)
    eps: float                     # text rms_norm_epsilon
    chunk: int                     # chunk_size, the suffix's tokens (50)
    steps: int                     # num_steps, the flow's Euler steps (10)
    state_dim: int                 # max_state_dim, the state_proj's input width (32)
    action_dim: int                # max_action_dim, the chunk's output width (32)
    lang_len: int                  # pad_language_to, the language part's fixed length (48)
    min_period: float
    max_period: float
    attention_bias: bool           # the text attention's Linear biases (false)
    mlp_bias: bool
    attention_mode: str            # "cross_attn": odd layers cross-attend
    self_attn_every_n: int         # self-attend every n layers (2)

    @property
    def multiple_of(self) -> int:
        """lerobot's get_model_layers: an expert layer every `multiple_of` of the used VLM
        layers, named by the layer's index / multiple_of."""
        return self.layers // self.expert_layers

    def self_attends(self, li: int) -> bool:
        """Does expert layer i self-attend (the reference's rule: without "cross" always, else
        every `self_attn_every_n` layers)? The others cross-attend the prefix's cache."""
        cross = "cross" in self.attention_mode
        return (not cross) or (self.self_attn_every_n > 0 and li % self.self_attn_every_n == 0)

    @staticmethod
    def from_hf(policy_dir, vlm_dir=None) -> "Spec":
        """The Spec of a lerobot policy directory (its config.json) over its VLM's. The
        VLM's checkpoint dir defaults to the policy config's `vlm_model_name`'s hub cache
        snapshot (`hf_snapshot`) -- `load_spec` reaches everything else."""
        policy_dir = Path(policy_dir)
        if vlm_dir is None:
            c = json.loads((policy_dir / "config.json").read_text())
            vlm_dir = hf_snapshot(c["vlm_model_name"])
        policy_dir, vlm_dir = Path(policy_dir), Path(vlm_dir)
        c = json.loads((policy_dir / "config.json").read_text())
        v = json.loads((vlm_dir / "config.json").read_text())["text_config"]
        hidden = v["hidden_size"]
        expert_hidden = int(hidden * c["expert_width_multiplier"])
        # lerobot's get_intermediate_size: 2/3 of the width, times 4, a multiple of 256
        nd = int(2 * expert_hidden / 3)
        expert_intermediate = 256 * ((int(4 * nd) + 255) // 256)
        return Spec(hidden=hidden, expert_hidden=expert_hidden,
                    intermediate=v["intermediate_size"], expert_intermediate=expert_intermediate,
                    heads=v["num_attention_heads"], kv_heads=v["num_key_value_heads"],
                    head=v["head_dim"], layers=c["num_vlm_layers"],
                    expert_layers=c["num_expert_layers"] or c["num_vlm_layers"],
                    eps=v.get("rms_norm_eps", v.get("rms_norm_epsilon", 1e-5)),
                    chunk=c["chunk_size"], steps=c["num_steps"], state_dim=c["max_state_dim"],
                    action_dim=c["max_action_dim"], lang_len=c["tokenizer_max_length"],
                    min_period=c["min_period"], max_period=c["max_period"],
                    attention_bias=v.get("attention_bias", False), mlp_bias=v.get("mlp_bias", False),
                    attention_mode=c["attention_mode"], self_attn_every_n=c["self_attn_every_n_layers"])

    def inner_dimensions(self, vision=None):
        """The MM's K widths by stage, as the tensors name them: the text stack's (the
        q/k/v/MLP ins), the expert's (its projections and its cross layers' k/v) and, with
        a VisionSpec, the tower's and the connector's one (768 * scale**2)."""
        ks = {"text": (self.hidden, self.hidden, self.intermediate),
              "expert": (self.expert_hidden, self.kv_heads * self.head, self.expert_intermediate)}
        if vision is not None:
            ks["tower"] = (vision.hidden, vision.intermediate)
            ks["connector"] = (vision.hidden * vision.scale ** 2,)
        return ks

    def check(self, cfg, vision=None) -> None:
        """Does this model map onto the openTPU design `cfg`? Unlike the decoder Specs
        (qwen3's) nothing here is required to divide: the plan's chunk padding takes any
        width (Spec.placement), so the checks are what no padding heals. The expert's
        GQA group is the LM kernels' own gate, kept conservative: the expert is no
        decoding loop here -- its steps are prefills of the chunk's tokens (50 rows) over
        the prefix's frozen K/V -- but a group the MXU's columns cannot hold will not
        run the attention either way. The ACT RAM's depth in blocks of D bounds every
        stage's inner K, tower and connector included."""
        bad = []
        if self.heads // self.kv_heads > cfg.MCOLS:
            bad.append(f"query group {self.heads // self.kv_heads} > MXU columns {cfg.MCOLS}")
        for stage, dims in self.inner_dimensions(vision).items():
            for k in dims:
                if k > cfg.ACT_BLOCKS * cfg.D:
                    bad.append(f"{stage}'s inner dimension {k} > ACT RAM "
                               f"{cfg.ACT_BLOCKS * cfg.D} ({cfg.ACT_BLOCKS} blocks of D {cfg.D})")
        if bad:
            raise ValueError("SmolVLA does not map onto this openTPU design: " + "; ".join(bad))

    def image(self, cfg: Config, W: dict, cap: int = 512, wformat: str = "int8",
              vision: "VisionSpec | None" = None, rows: int = 256,
              npatch: int = 1024) -> "Image":
        """The card's DRAM image (Image): the fused checkpoint's tensors (W, load_weights')
        at byte addresses in the run's format, the policy's work areas and the text stack's
        K/V cache. The vision side (the tower's and the connector's work areas) joins with
        `vision` (VisionSpec); the image is one slice's (the policy runs on one)."""
        return Image(self, cfg, W, cap=cap, wformat=wformat, vision=vision, rows=rows,
                     npatch=npatch)





def rmsnorm(x, w, eps):
    """transformers' RMSNorm in the hand loop's float32: x * w / sqrt(mean(x^2) + eps)."""
    v = (x.astype(np.float32) ** 2).mean(-1, keepdims=True) + np.float32(eps)
    return x * w / np.sqrt(v)


def silu(x):
    with np.errstate(over="ignore"):     # x very negative's exp(x) overflows to inf; x/inf = 0
        return x / (1.0 + np.exp(-x))


def linear(x, w, b=None):
    """An nn.Linear's `x @ W.T (+b)`: the checkpoint's row-major weight."""
    y = x @ w.T
    return y + b if b is not None else y


def mlp(x, gate, up, down):
    return linear(silu(linear(x, gate)) * linear(x, up), down)


def layer_norm(x, w, b, eps):
    """torch's nn.LayerNorm: the last axis's mean and biased variance, x's standard score
    times the gain plus the bias."""
    mu = x.mean(-1, keepdims=True)
    v = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(v + np.float32(eps)) * w + b


def gelu_pytorch_tanh(x):
    """transformers' GELUPyTorch: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))."""
    return np.float32(0.5) * x * (
        np.float32(1.0) + np.tanh(np.float32(np.sqrt(2.0 / math.pi)) *
                                  (x + np.float32(0.044715) * x ** 3))
    )


def pixel_shuffle(x, scale):
    """transformers' SmolVLMConnector.pixel_shuffle: the patch rows' (h, w, d) block grid
    regrouped to fewer tokens of `scale**2`* the channels: [B, h, w, d] -> [B, h/scale,
    w/scale, d * scale**2], the rows of the transpose order the source does."""
    b, seq, dim = x.shape
    height = width = int(round(np.sqrt(seq)))
    x = x.reshape(b, height, width, dim)
    x = x.reshape(b, height, width // scale, dim * scale)          # width-run merge
    x = x.transpose(0, 2, 1, 3)                                    # [b, w/s, h, d*s]
    x = x.reshape(b, width // scale, height // scale, dim * scale * scale)
    x = x.transpose(0, 2, 1, 3)                                    # back to h, w rows
    return x.reshape(b, seq // (scale * scale), dim * scale * scale)


@dataclass
class VisionSpec:
    """SmolVLM2's SigLIP tower and connector, as its vision_config and the model's
    `scale_factor` name them."""
    hidden: int                    # vision hidden_size (768)
    heads: int                     # vision num_attention_heads (12)
    head: int                      # hidden // heads (64)
    layers: int                    # num_hidden_layers (12)
    intermediate: int              # mlp's width (3072)
    channels: int                  # num_channels (3)
    patch: int                     # patch_size (16)
    image_size: int                # the config's (512): the position table is
                                   # (image_size // patch)**2 entries
    act: str                       # hidden_act ("gelu_pytorch_tanh")
    ln_eps: float                  # layer_norm_eps (1e-6)
    scale: int                     # the model's scale_factor (4): pixel_shuffle then
                                   # one projection `hidden * scale**2` -> text hidden

    @staticmethod
    def from_hf(policy_dir, vlm_dir=None) -> "VisionSpec":
        """The VisionSpec of the VLM checkpoint's config over a policy's directory (the
        policy's own, for `scale_factor`); the hub config's `vision_config` leaves the
        SmolVLMVisionConfig class's defaults unset, so they are the fallbacks. The VLM's
        checkpoint dir defaults to the policy config's `vlm_model_name`'s hub cache."""
        policy_dir = Path(policy_dir)
        if vlm_dir is None:
            vlm_dir = hf_snapshot(json.loads((policy_dir / "config.json").read_text())["vlm_model_name"])
        vlm_dir = Path(vlm_dir)
        v = json.loads((vlm_dir / "config.json").read_text())
        c = v.get("vision_config", {})
        scale = v.get("scale_factor")
        if scale is None and policy_dir is not None:
            scale = json.loads((Path(policy_dir) / "config.json").read_text()).get("scale_factor")
        return VisionSpec(hidden=c["hidden_size"], heads=c["num_attention_heads"],
                          head=c["hidden_size"] // c["num_attention_heads"],
                          layers=c.get("num_hidden_layers", 12),
                          intermediate=c.get("intermediate_size", 3072),
                          channels=c.get("num_channels", 3), patch=c["patch_size"],
                          image_size=c["image_size"], act=c.get("hidden_act", "gelu_pytorch_tanh"),
                          ln_eps=c.get("layer_norm_eps", 1e-6),
                          scale=scale or 4)


# ---- the card's plan: what the tensors are and where they land ----------------------

FORMAT_BITS = {"fp32": 32, "bf16": 16, "int8": 8, "int4": 4, "fp4": 4, "nvfp4": 4}
# uniform formats only (opentpu/llm/formats.py: these wformats stay uniform); nvfp4's
# block scales are not part of this plan yet, the kernels stage is where they enter

NATIVE_BITS = {"BOOL": 8, "U8": 8, "I8": 8, "U16": 16, "I16": 16, "U32": 32, "I32": 32,
               "I64": 64, "U64": 64, "F16": 16, "BF16": 16, "F32": 32, "F64": 64}

CHECKPOINT_PREFIX_HUB = "model."            # the VLM's checkpoint's tensors' prefix
CHECKPOINT_PREFIX_VLM = "model.vlm_with_expert.vlm."    # the policy's VLM overlays
CHECKPOINT_PREFIX_WRAP = "model.vlm_with_expert."       # its wrapper (the expert under it)


def from_hf_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    """A tensor's shape as its plan reads it: every matrix ([out, in], 2-D) verbatim; a
    conv's [out, ch, kh, kw] as the [out, ch * kh * kw] matrix its window order (the
    patch conv's, VisionReference's embeddings) is -- the K it streams."""
    return shape if len(shape) <= 2 else (shape[0], int(np.prod(shape[1:])))


@dataclass
class Tensor:
    """A checkpoint tensor as its card placement names it: its canonical name (the numpy
    reference's), its stage, its shapes and widths in the run's format and its K padding.
    Norms and vectors stay verbatim (their LN/`rmsnorm` folds or copies belong to the
    kernels' builds, as MiniCPM-V's tower does, docs/minicpmv.md 4)."""

    name: str
    shape: tuple[int, ...]
    native: str                  # the checkpoint's dtype name, "F32" / "BF16"
    stage: str                   # "tower", "connector", "text", "expert" or "heads"
    fmt: str                     # the card runs it in this uniform format
    kpad: int = 0                # the MMs' K padded to cfg.S * cfg.D; 0: kept verbatim (1-D)

    @property
    def k(self) -> int:
        """The MM's K width here: the padded one, or the tensor's own for the verbatim."""
        return self.kpad or self.shape[-1]

    @property
    def rows(self) -> int:
        """The M side's elements: the leading axes' product (a vector is one row)."""
        p = 1
        for n in self.shape[:-1]:
            p *= n
        return p

    def native_bytes(self) -> int:
        return (self.rows * self.shape[-1] * NATIVE_BITS[self.native] + 7) // 8

    def bytes(self) -> int:
        """The placed bytes: the K-padded rows in the run's format."""
        return (self.rows * self.k * FORMAT_BITS[self.fmt] + 7) // 8


def canonical(name: str, source: str) -> str:
    """A checkpoint tensor's name as the reference weights name them (`Reference`'s and
    `VisionReference`'s dicts): the VLM's every key under `vlm.`; the policy's overlays
    (`model.vlm_with_expert.*`) renamed the same way, its expert without the wrapper, its
    wrapper tensors (`model.state_proj.*`) without the `model.`."""
    if source == "hub":
        return "vlm." + name              # `lm_head.weight` too (the text stage's)
    if name.startswith(CHECKPOINT_PREFIX_VLM):
        return "vlm." + name[len(CHECKPOINT_PREFIX_VLM):]
    return name[len(CHECKPOINT_PREFIX_HUB):] if name.startswith(CHECKPOINT_PREFIX_HUB) else name


def stage_of(canonical_name: str) -> str:
    """The stage a canonical tensor belongs to: the tower's `vlm.model.vision_model.*` and
    the connector's `vlm.model.connector.*` (the images' math, once per camera), the text
    stack's `vlm.model.text_model.*` and its `vlm.lm_head` (once per prompt), the expert's
    `vlm_with_expert.lm_expert.*` (every Euler step), everything else the wrapper's heads
    (state / time / action projections)."""
    if canonical_name.startswith("vlm.model.vision_model."):
        return "tower"
    if canonical_name.startswith("vlm.model.connector."):
        return "connector"
    if canonical_name.startswith("vlm_with_expert.lm_expert."):
        return "expert"
    if canonical_name.startswith("vlm.model.") or canonical_name == "vlm.lm_head.weight":
        return "text"
    return "heads"


@dataclass
class Placement:
    """The card's tensor placement plan of one SmolVLA checkpoint, before any kernels: the
    tensors by stage with their per-format placed sizes, against an openTPU `Config` (the
    design point the padding follows: K chunks of `cfg.S * cfg.D`; DRAM per slice
    `cfg.DRAM_BYTES`). The exact DRAM image (byte addresses per slice, formats per tensor
    kind, the piece tables) is the kernels stage's `Spec.image` to write -- this class tells
    it what to expect and fails early on what cannot fit."""

    cfg: "Config"
    tensors: list                # [Tensor], the fused checkpoints' names, overlays resolved
    pads: dict                   # tensor name -> the last axis's (width, padded) where padded
    stages: tuple                # "tower", "connector", "text", "expert", "heads"

    @classmethod
    def from_checkpoint(cls, policy_dir, vlm_dir=None, wformat="bf16", cfg=None) -> "Placement":
        """The fused (the VLM's checkpoint first, the policy's overlays over it) inventory:
        `read_safetensors_headers`' shapes without the weights, canonical names by
        `canonical`, staging by `stage_of`, the K padding to the design's chunks."""
        from ..isasim import Config as Cf              # noqa: F401  (the fields' types only)
        if wformat not in FORMAT_BITS:
            raise ValueError(f"an unsupported uniform format: {wformat}")
        cfg = cfg or default_cfg()                     # the target card's by default
        policy_dir, vlm_dir = Path(policy_dir), Path(vlm_dir) if vlm_dir else hf_snapshot(
            json.loads((Path(policy_dir) / "config.json").read_text())["vlm_model_name"])
        c = json.loads((policy_dir / "config.json").read_text())
        used_layers = c["num_vlm_layers"]   # lerobot truncates the VLM's text stack to these
        inv = {}
        for path, src in ((next(vlm_dir.glob("*.safetensors")), "hub"),
                          (next(policy_dir.glob("*.safetensors")), "policy")):
            for name, (shape, dtype, _n) in read_safetensors_headers(path).items():
                cn = canonical(name, src)
                # the hub's text stack's extra layers nobody's copy: the policy truncates
                # to `num_vlm_layers` (its overlay only has those), the plan drops the rest
                if src == "hub" and ".text_model.layers." in cn:
                    i = int(cn.split(".")[4])
                    if i >= used_layers:
                        continue
                inv[cn] = (name, shape, dtype)
        chunk = cfg.S * cfg.D
        tensors, pads = [], {}
        for name, (_orig, shape, dtype) in inv.items():
            st = stage_of(name)
            shape = from_hf_shape(shape)              # the conv's (out, c * kh * kw) matrix
            kpad = (-shape[-1]) % chunk if len(shape) > 1 else 0
            if kpad:
                pads[name] = (shape[-1], shape[-1] + kpad)
                kpad += shape[-1]
            tensors.append(Tensor(name, shape, dtype, st, wformat, kpad))
        order = ("tower", "connector", "text", "expert", "heads")
        tensors.sort(key=lambda t: (order.index(t.stage), t.name))
        return cls(cfg, tensors, pads, tuple(s for s in order if s in {t.stage for t in tensors}))

    def stage(self, name):
        """The stage's tensors."""
        return [t for t in self.tensors if t.stage == name]

    def placed_bytes(self, stage=None) -> int:
        """The placement's bytes: the K-padded rows in the run's format."""
        return sum(t.bytes() for t in (self.tensors if stage is None else self.stage(stage)))

    def native_bytes(self) -> int:
        return sum(t.native_bytes() for t in self.tensors)

    def fits(self) -> bool:
        """The placed bytes against this design's DRAM, total over the slices."""
        return self.placed_bytes() <= self.cfg.S * self.cfg.DRAM_BYTES

    def pieces(self, slot_bytes, stages=None) -> list:
        """The staged tensors: (tensor, its pieces' count, one piece's rows), a tensor
        whose placed bytes exceed the expert slot's byte budget cut along its rows, ordered
        by the stage's tensors. `slot_bytes` an expert slot's bytes (MiniCPM-V's staging
        budget shares qwen35-35b's: VisionImage.MAX_PIECE 1,712,128)."""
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


def default_cfg():
    """The design point the plan pads to when none is given: the target card's, whatever
    the environment or `OTPU_TARGET` selects (the YPCB-00338 card by default)."""
    from ..isasim import board_config
    return board_config()


# ---- the card's DRAM image ----------------------------------------------------------

WEIGHT_FORMATS = ("int8", "int4", "fp4", "nvfp4")   # the MXU's weight formats (quantize_mxu)


def load_weights(policy_dir, vlm_dir=None) -> dict:
    """The fused checkpoint as float32 numpy arrays under the reference's names
    (`Reference.from_hf`'s composition): the VLM's checkpoint first, the policy's `model.*`
    keys over it (its `model.vlm_with_expert.vlm.*` overlays renamed the same way). The
    card image's build reads this; the hub's text layers beyond `num_vlm_layers` stay in
    the dict -- the image drops them, as the Placement does."""
    policy_dir = Path(policy_dir)
    if vlm_dir is None:
        vlm_dir = hf_snapshot(json.loads((policy_dir / "config.json").read_text())["vlm_model_name"])
    weights = {}
    weights.update({"vlm." + k: x
                    for k, x in read_safetensors(next(Path(vlm_dir).glob("*.safetensors"))).items()})
    for k, x in read_safetensors(next(policy_dir.glob("*.safetensors"))).items():
        if k.startswith("model.vlm_with_expert.vlm."):
            # the policy's copy over the hub's, renamed the canonical()'s way: the whole
            # `model.vlm_with_expert.vlm.` prefix out, `vlm.` in
            weights["vlm." + k[len("model.vlm_with_expert.vlm."):]] = x
        elif k.startswith("model."):
            weights[k[len("model."):]] = x
        else:
            weights[k] = x              # the policy's own (the normalize buffers, ...)
    return weights


class Image:
    """SmolVLA's card DRAM image (one slice): the fused checkpoint's tensors (`W`,
    load_weights') at byte addresses in the Placement's order (tower, connector, text,
    expert, heads), every matrix quantized in the run's format with its K zero-padded to
    whole S * D chunks (the plan's paddings: the text's 960 -> 1024, the expert's 720 ->
    768, its cross layers' 320 -> 384), the norms and biases fp32 verbatim. After the
    weights, the policy's areas: the text stack's K/V cache (`cap` tokens of the prefix's;
    the expert's self layers append the chunk's own rows after them, its cross layers read
    them re-projected -- and the prefix's K/V again in fp32, `xk`/`xv`, the re-projection's
    operands), the tower's crop work areas (the host's patch rows P and position rows E, the
    residual X, the heads' Q and the outputs O, the KV scratch), the connector's shuffled
    rows and output, the prefix's rows (padded to the projections' K), its RoPE rows and the
    additive mask tiles (the host's), the expert's suffix and cross mask tiles and its
    RoPE rows, the chunk's rows, the step's time embedding and the flow's x and actions.

    The hub VLM's text layers beyond `num_vlm_layers` are dropped (the policy truncates to
    them: the Placement's rule). The embedding table and the lm_head are placed like any
    weight (the plan's parity) -- the policy's runs gather the language rows on the host,
    so they are placed but unread by the kernels. build() fills the image (one: the policy
    runs on one slice); `at` names every tensor's addresses, descriptors() gives the
    kernels' views."""

    def __init__(self, spec: Spec, cfg: Config, W: dict, cap: int = 512, wformat: str = "int8",
                 vision: "VisionSpec | None" = None, rows: int = 256, npatch: int = 1024):
        if wformat not in WEIGHT_FORMATS:
            raise ValueError(f"an unsupported weight format: {wformat} (the MXU's: "
                             f"{', '.join(WEIGHT_FORMATS)})")
        if cfg.S != 1:
            raise ValueError("the policy runs on one slice")
        spec.check(cfg, vision)
        self.spec, self.cfg, self.cap = spec, cfg, cap
        self.wformat, self.vision, self.W = wformat, vision, W
        D, chunk = cfg.D, cfg.S * cfg.D
        self.dp = -(-spec.head // D) * D              # the padded head width (64 -> 128)
        # the residual rows are the projections' K, padded to whole chunks (the QACT needs D
        # blocks): the prefix's 960 -> 1024, the expert's 720 -> 768, the actions' 32 -> 128
        self.hp = spec.hidden + (-spec.hidden) % chunk
        self.he = spec.expert_hidden + (-spec.expert_hidden) % chunk
        self.ha = spec.action_dim + (-spec.action_dim) % chunk
        # the expert's cross layers (the ones that re-project the prefix's cache)
        self.cross_layers = [i for i in range(spec.layers) if not spec.self_attends(i)]
        self.npatch, self.nvis = npatch, (npatch // vision.scale ** 2 if vision else 0)
        self.kp = (vision.channels * vision.patch * vision.patch if vision is None else
                   vision.channels * vision.patch * vision.patch +
                   (-(vision.channels * vision.patch * vision.patch)) % chunk)
        order = ("tower", "connector", "text", "expert", "heads")
        inv = []
        for name, arr in W.items():
            st = stage_of(name)
            if st == "text" and name.startswith("vlm.model.text_model.layers.") \
                    and int(name.split(".")[4]) >= spec.layers:
                continue                              # the hub's layers the policy truncates
            inv.append((name, from_hf_shape(tuple(arr.shape)), st))
        inv.sort(key=lambda t: (order.index(t[2]), t[0]))
        b = _Bump()
        self.tensors, self.at = [], {}
        for name, shape, st in inv:
            if len(shape) == 2:
                n, k = shape
                kpad = k + (-k) % chunk
                sizes = (n * Q.row_bytes(kpad, wformat, D), n * Q.scale_bytes(kpad, wformat, D))
                addrs = (b.alloc(sizes[0]), b.alloc(sizes[1]))
            else:
                kpad, sizes, addrs = 0, (4 * shape[0], 0), (b.alloc(4 * shape[0]), 0)
            self.tensors.append((name, shape, st, kpad, sizes, addrs))
            self.at[name] = addrs
        self.weights_end = b.next
        # the text stack's K/V cache (KVDesc's layout; the expert's cross layers re-project
        # it, its self layers attend it with the step's own rows in the scratch). V^T is
        # untiled (VitKV: rows `cap` tokens wide): the prefix kernel appends a mask group's
        # rows at a loop-dependent token, which a tiled V^T refuses.
        self.kv, ksb = [], k_scale_bytes(self.dp, D)
        for _ in range(spec.layers):
            heads = {}
            for h in range(spec.kv_heads):
                heads[h] = {"k": b.alloc(cap * self.dp), "ks": b.alloc(cap * ksb),
                            "vt": b.alloc(self.dp * cap), "vs": b.alloc(4 * cap)}
            self.kv.append(VitKV(heads, cap, self.dp, D, cfg.S, 0, dv=spec.head))
        self.kv_bytes = b.next - self.weights_end
        # the policy's areas (the kernels' contract; the host writes the fp32 inputs)
        io = {}
        if vision is not None:
            C = vision.hidden
            nvis = self.nvis
            io.update(P=b.alloc(4 * npatch * self.kp),   # the host's patch rows, window order
                      E=b.alloc(4 * npatch * C),      # the position table's rows (the host's)
                      X=b.alloc(4 * npatch * C),      # the tower's residual
                      Q=b.alloc(4 * vision.heads * npatch * self.dp),   # [heads][npatch, dp]
                      O=b.alloc(4 * npatch * C),      # the attention's outputs
                      vis=b.alloc(4 * nvis * C * vision.scale ** 2),    # the shuffled rows
                      img=b.alloc(4 * nvis * spec.hidden))              # the connector's out
            kvh = {}
            for h in range(vision.heads):             # the tower's KV scratch (VitKV's)
                kvh[h] = {"k": b.alloc(npatch * self.dp), "ks": b.alloc(npatch * ksb),
                          "vt": b.alloc(self.dp * npatch), "vs": b.alloc(4 * npatch)}
            io["kv_tower"] = kvh
        io.update(prefix=b.alloc(4 * rows * self.hp),      # the host's prefix rows (padded)
                  rope=b.alloc(4 * rows * spec.head),      # their RoPE rows (cos, sin)
                  # the prefix's additive mask tiles (kernels/attention.py's Additive):
                  # the query groups of MCOLS rows x the key blocks of ATTN_BLOCK, a tile
                  # MCOLS x (ATTN_BLOCK + 1) (its row stride's pad word)
                  mask=b.alloc((-(-rows // cfg.MCOLS) * -(-cap // ATTN_BLOCK)
                                * cfg.MCOLS * (ATTN_BLOCK + 1) * 4)),
                  # the expert's additive mask tiles: the suffix's rows (the prefix's pads and
                  # the suffix's causal rows; groups of MCOLS x the key blocks over the cache's
                  # prefix + chunk rows) and the cross layers' prefix-only one (one tile a
                  # block, its MCOLS rows all the prefix's pads)
                  smask=b.alloc((-(-spec.chunk // cfg.MCOLS) * -(-cap // ATTN_BLOCK)
                                 * cfg.MCOLS * (ATTN_BLOCK + 1) * 4)),
                  cmask=b.alloc((-(-cap // ATTN_BLOCK) * cfg.MCOLS * (ATTN_BLOCK + 1) * 4)),
                  # the suffix's RoPE rows (positions P + r for K and the self layers' q, 0..chunk-1
                  # for the cross layers' q) and the expert's rows and actions
                  srope=b.alloc(4 * spec.chunk * spec.head),
                  qrope=b.alloc(4 * spec.chunk * spec.head),
                  chunk=b.alloc(4 * spec.chunk * self.he),
                  time=b.alloc(4 * self.he),             # the step's time embedding (host's)
                  x_t=b.alloc(4 * spec.chunk * self.ha),
                  act=b.alloc(4 * spec.chunk * spec.action_dim))
        self.io, self.rows = io, rows
        # the prefix's K/V for the expert's cross layers, fp32 as the prefix's pass computed
        # them (the re-projection's input: the card cannot read the int8 cache as an operand)
        self.xk, self.xv = {}, {}
        for i in self.cross_layers:
            self.xk[i] = b.alloc(4 * rows * spec.kv_heads * spec.head)
            self.xv[i] = b.alloc(4 * rows * spec.kv_heads * spec.head)
        self.nbytes = b.next
        if self.nbytes > cfg.DRAM_BYTES:
            raise MemoryError(f"the policy's image needs {self.nbytes / 2**20:.0f} MiB, "
                              f"DRAM_BYTES is {cfg.DRAM_BYTES / 2**20:.0f} MiB")

    def weight_bytes(self, stage=None) -> int:
        """The placed weights' bytes (data and scale rows), a stage's or the total."""
        return sum(d + s for name, shape, st, kpad, (d, s), addrs in self.tensors
                   if stage is None or st == stage)

    def build(self, W: dict | None = None) -> np.ndarray:
        """The DRAM image: every matrix quantized in place (Q.quantize_mxu over its
        K-padded rows), the fp32 tensors verbatim (ftz), the caches and areas zero. The
        tower's LayerNorm biases fold into the next linears' (kernels/vit.py's layernorm_q
        has no bias; MiniCPM-V's rule: W (y + b) = W y + W b, exact) -- the tower's
        layer_norm{1,2}.bias stay zero in the image and the linears' biases carry them."""
        W = W or self.W
        D = self.cfg.D
        img = np.zeros(self.nbytes, np.uint8)

        def put(addr, a):
            v = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
            img[addr:addr + v.size] = v

        folded = {}
        if self.vision is not None:
            for i in range(self.vision.layers):
                p = f"vlm.model.vision_model.encoder.layers.{i}."
                # LN1's bias into the projections of the normed rows (q, k, v; the out_proj
                # acts on the attention's output: its bias stays), LN2's into fc1's (fc2's
                # too acts on the gelu's): vit.py's layernorm_q has no bias
                for n in ("q_proj", "k_proj", "v_proj"):
                    folded[p + f"self_attn.{n}.bias"] = \
                        np.asarray(W[p + f"self_attn.{n}.bias"], np.float32) + \
                        np.asarray(W[p + f"self_attn.{n}.weight"], np.float32) @ \
                        np.asarray(W[p + "layer_norm1.bias"], np.float32)
                folded[p + "mlp.fc1.bias"] = \
                    np.asarray(W[p + "mlp.fc1.bias"], np.float32) + \
                    np.asarray(W[p + "mlp.fc1.weight"], np.float32) @ \
                    np.asarray(W[p + "layer_norm2.bias"], np.float32)

        for name, shape, st, kpad, sizes, (da, sa) in self.tensors:
            if name in folded:
                put(da, F.ftz(folded[name]))
                continue
            a = np.asarray(W[name], np.float32)
            if kpad:
                m = np.zeros((shape[0], kpad), np.float32)
                m[:, :shape[1]] = a.reshape(shape[0], shape[1])
                q, s = Q.quantize_mxu(m, self.wformat, D)
                put(da, q)
                put(sa, s)
            else:
                put(da, F.ftz(a))
        return img

    def descriptors(self) -> SimpleNamespace:
        """The kernels' views: `q(name)` / `t(name)` (a placed matrix as QTensor.weight, an
        fp32 one as Tensor), `text_layer(li)` and `expert_layer(e)` (their weights, norms
        and K/V; the expert's cross layers' re-projections as `cross_kv`), the I/O areas as
        Tensors (`io`) and the tower's KV scratch (`kv_tower`, a VitKV over it)."""
        D, fmt = self.cfg.D, self.wformat
        placed = {t[0]: t for t in self.tensors}

        def q(name):
            _, shape, st, kpad, sizes, (da, sa) = placed[name]
            return QTensor.weight(da, sa, shape[0], kpad, fmt, D)

        def t(name):
            _, shape, st, kpad, sizes, (da, _sa) = placed[name]
            return DevTensor(Affine(da), tuple(shape), (1,) * len(shape))

        def stack(prefix, kind):
            ns = SimpleNamespace(g_in=t(prefix + "input_layernorm.weight"),
                                 g_post=t(prefix + "post_attention_layernorm.weight"),
                                 wq=q(prefix + "self_attn.q_proj.weight"),
                                 wk=q(prefix + "self_attn.k_proj.weight"),
                                 wv=q(prefix + "self_attn.v_proj.weight"),
                                 wo=q(prefix + "self_attn.o_proj.weight"),
                                 wg=q(prefix + "mlp.gate_proj.weight"),
                                 wu=q(prefix + "mlp.up_proj.weight"),
                                 wd=q(prefix + "mlp.down_proj.weight"))
            if kind == "text":
                ns.kv = None      # (set by text_layer: the layer's own cache)
            return ns

        def text_layer(li):
            ns = stack(f"vlm.model.text_model.layers.{li}.", "text")
            ns.kv, ns.kvs = self.kv[li], [self.kv[li]]    # (qwen3's op layouts: one cache)
            ns.qn = ns.kn = None                          # (SmolVLM's stack has no q/k norm)
            if li in self.xk:                             # (the expert's cross layer's input)
                nk = self.spec.kv_heads * self.spec.head
                ns.xk = _tdesc(self.xk[li], (self.rows, nk))
                ns.xv = _tdesc(self.xv[li], (self.rows, nk))
            return ns

        def expert_layer(e, li=None):
            ns = stack(f"vlm_with_expert.lm_expert.layers.{e}.", "expert")
            ns.norm = t("vlm_with_expert.lm_expert.norm.weight")
            i = e * self.spec.multiple_of if li is None else li
            ns.kv, ns.kvs = self.kv[i], [self.kv[i]]      # (the VLM layer's cache it reads)
            if not self.spec.self_attends(i):
                p = f"vlm_with_expert.lm_expert.layers.{e}.self_attn."
                ns.cross_kv = (q(p + "k_proj.weight"), q(p + "v_proj.weight"))
                ns.xk = _tdesc(self.xk[i], (self.rows, self.spec.kv_heads * self.spec.head))
                ns.xv = _tdesc(self.xv[i], (self.rows, self.spec.kv_heads * self.spec.head))
            return ns

        s, mc = self.spec, self.cfg.MCOLS
        ng, nb = -(-self.rows // mc), -(-self.cap // ATTN_BLOCK)
        sg = -(-s.chunk // mc)
        # the mask tiles as their rows: (group, block) x the group's rows, each ATTN_BLOCK
        # entries + its pad word
        shapes = {"prefix": (self.rows, self.hp), "rope": (self.rows, s.head),
                  "mask": (ng * nb * mc, ATTN_BLOCK + 1),
                  "smask": (sg * nb * mc, ATTN_BLOCK + 1),
                  "cmask": (nb * mc, ATTN_BLOCK + 1),
                  "srope": (s.chunk, s.head), "qrope": (s.chunk, s.head),
                  "chunk": (s.chunk, self.he), "time": (self.he,),
                  "x_t": (s.chunk, self.ha), "act": (s.chunk, s.action_dim)}
        io = {k: _tdesc(v, shapes.get(k, (self.rows, self.spec.hidden)))
              for k, v in self.io.items() if k != "kv_tower"}
        return SimpleNamespace(q=q, t=t, text_layer=text_layer, expert_layer=expert_layer,
                               spec=self.spec, cfg=self.cfg, io=io, kv=self.kv)


def _tdesc(addr: int, shape) -> DevTensor:
    shape = tuple(shape)
    strides, st = [], 1
    for n in reversed(shape):
        strides.append(st)
        st *= n
    return DevTensor(Affine(addr), shape, tuple(reversed(strides)))


class Vision:
    """The SigLIP tower's and the connector's runs on the card (kernels/vit.py's phases,
    as MiniCPM-V's VisionImage runs its tower -- without its windows, merger and pieces:
    SmolVLA's tower is pre-norm with full bidirectional attention over the crop, and its
    connector is the pixel_shuffle's regroup (the host's: pure data movement, no arithmetic)
    and one projection. The Image's areas hold the work: P the host's patch rows (the
    window order (c, kh, kw), K-padded), E the position table's rows at the NaViT
    bucketized ids, X the residual, the heads' Q, O, the KV scratch, vis the shuffled rows
    and img the connector's output. The tower's LayerNorm biases fold into the next
    linears' at the Image's build. encode returns the connector's rows unscaled (the
    prefix's sqrt(hidden) is embed_prefix's, the host's)."""

    def __init__(self, im: Image):
        if im.vision is None:
            raise ValueError("the image has no vision side (Spec.image's vision)")
        if im.npatch % im.cfg.D:
            raise ValueError(f"the tower's crop area holds {im.npatch} patches: its KV "
                             f"scratch's V^T row stride (the MM's rs) must be a whole D block")
        self.im, self.vs = im, im.vision
        F = self.vs.intermediate
        chunk = 256 if F % 256 == 0 else F      # the MLP's F chunk (3072: 12 of 256)
        if F % chunk or chunk % im.cfg.D:
            raise ValueError(f"the tower's MLP width {F} has no card chunk (256 or F, "
                             f"a multiple of D {im.cfg.D})")
        self.chunk = chunk
        self.dp, self.npatch, self.nvis = im.dp, im.npatch, im.nvis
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
            kv=VitKV(io["kv_tower"], n, dp, D, 1, 0, dv=d),
            emb=SimpleNamespace(
                wp=dsc.q("vlm.model.vision_model.embeddings.patch_embedding.weight"),
                bp=dsc.t("vlm.model.vision_model.embeddings.patch_embedding.bias")),
            post=(dsc.t("vlm.model.vision_model.post_layernorm.weight"),
                  dsc.t("vlm.model.vision_model.post_layernorm.bias")))

    def layer(self, li):
        """Encoder layer li's weights (its LayerNorm biases folded into the linears' at the
        Image's build)."""
        dsc = self.im.descriptors()
        p = f"vlm.model.vision_model.encoder.layers.{li}."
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
        R = R or min(16, cfg.act_rows)
        eps, sc = vs.ln_eps, 1.0 / math.log(2.0) / math.sqrt(vs.head)
        v = self.descriptors()
        dsc = self.im.descriptors()

        def tr(kernel, **kw):
            b = kernel.trace(cfg, 0, {"v": v, **kw})
            return [b.finish()], list(b.run_args)      # (one program a slice, its run args)

        # the connector's projection runs after the host's shuffle (encode writes vis); its
        # K (the scale^2 x hidden columns) is wider than TMEM: parts of C columns
        K = vs.hidden * vs.scale ** 2
        C = 1024 if K > 1024 and K % 1024 == 0 else K
        P = {"embed": tr(VK.vit_embed, N=N, R=R)}
        runs = [("embed", {})]
        for i in range(vs.layers):
            lw = self.layer(i)
            P[f"q{i}"] = tr(VK.vit_qkv, lw=lw, src=v.X, N=N, R=R, eps=eps)
            P[f"a{i}"] = tr(VK.vit_attend, N=N, scale=sc, block=block)
            P[f"o{i}"] = tr(VK.vit_out_mlp, lw=lw, dst=v.X, N=N, R=R, eps=eps,
                            chunk=self.chunk, post=v.post if i == vs.layers - 1 else None)
            runs += [(f"q{i}", {}), (f"a{i}", {}), (f"o{i}", {})]
        P["project"] = tr(VK.vit_project,
                          w=dsc.q("vlm.model.connector.modality_projection.proj.weight"),
                          src=_tdesc(self.im.io["vis"], (N // vs.scale ** 2, K)),
                          dst=_tdesc(self.im.io["img"], (N // vs.scale ** 2,
                                                         self.im.spec.hidden)),
                          N=N // vs.scale ** 2, R=R, C=C)
        return P, runs

    def host_rows(self, P, size) -> tuple:
        """The host's rows of a full grid's crop: its patch rows padded to the card's K
        (the window order (c, kh, kw)), and the position table's rows at the reference's
        NaViT bucketized ids (a full grid's fractions are i / n, bucketized right)."""
        vs, im = self.vs, self.im
        h, w = size
        N = h * w
        n_side = vs.image_size // vs.patch
        p = np.zeros((N, im.kp), np.float32)
        p[:, :P.shape[1]] = P
        boundaries = np.arange(np.float32(1.0) / n_side, np.float32(1.0),
                               np.float32(1.0) / n_side, dtype=np.float32)
        frac_h = np.minimum(np.arange(h, dtype=np.float32) * (np.float32(1.0) / h),
                            np.float32(1.0 - 1e-6))
        frac_w = np.minimum(np.arange(w, dtype=np.float32) * (np.float32(1.0) / w),
                            np.float32(1.0 - 1e-6))
        ids = (np.searchsorted(boundaries, frac_h, side="right")[:, None] * n_side
               + np.searchsorted(boundaries, frac_w, side="right")[None, :]).reshape(-1)
        pos = im.W["vlm.model.vision_model.embeddings.position_embedding.weight"]
        return p, np.asarray(pos[ids], np.float32)

    def encode(self, backend, P, size, cache=None):
        """One crop through the tower and the connector on `backend` (a qwen3 backend:
        write, run, read; one that runs words gets each program assembled once): P its patch
        rows [h w, 3 p^2] in the window order, size its (h, w) in patches (any grid; the
        policy's is a square). Returns the connector's rows [h w / scale^2, hidden]."""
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
        p, e = self.host_rows(P, size)
        s = 0
        backend.write(s, self.im.io["P"], p)
        backend.write(s, self.im.io["E"], e)
        for name, vals in runs:
            prog, ra = P_[name]
            _run(backend, prog, ra, vals)
        x = backend.read(s, self.im.io["X"], 4 * N * vs.hidden).view(np.float32).reshape(N, vs.hidden)
        nvis = N // vs.scale ** 2
        backend.write(s, self.im.io["vis"], pixel_shuffle(x[None, :, :], vs.scale)[0])
        prog, ra = P_["project"]                      # (the shuffle's rows are in vis now)
        _run(backend, prog, ra, {})
        return backend.read(s, self.im.io["img"], 4 * nvis * self.im.spec.hidden) \
            .view(np.float32).reshape(nvis, self.im.spec.hidden)


class Prefix:
    """The host's composition of the prefix run's card inputs (embed_prefix's rows and the
    attention's masks), written to the Image's areas: the prefix rows (the cameras'
    connector rows and the language tokens' embedding rows, each sqrt(hidden)-scaled, then
    the state's row through state_proj), their pads, kinds and positions, the RoPE rows
    (lerobot's wavelength 10000 at the positions -- the padded rows repeat the last real
    one's, as the reference's cumsum does), and the additive mask tiles the card's
    attention adds to its scores (kernels/attention.py's Additive: -0 where the key counts,
    -inf where not; a tile is MCOLS query rows x ATTN_BLOCK key entries + its pad word,
    the query groups and key blocks in order). One batch item a compose (the policy's
    batch runs compose each). The tiles' query rows past the row count are all -inf (never
    queried); the keys past it are masked in every tile.

    The expert's inputs come with them: the suffix's mask tiles (its chunk rows see the
    prefix's pads and the chunk's causal rows) and the cross layers' prefix-only ones, and
    the suffix's RoPE rows -- the positions after the prefix's (P + r) for the self layers
    and 0 .. chunk-1, the prefix's re-zeroing, for the cross layers' queries."""

    def __init__(self, im: Image):
        self.im = im

    def compose(self, backend, W: dict, lang_tokens, lang_pad, state, images) -> tuple:
        """The reference's embed_prefix inputs: `lang_tokens` [B, lang_len], `lang_pad`
        [B, lang_len], `state` [B, state_dim], `images` the cameras' connector rows
        [B, nvis, hidden] (Vision.encode's, unscaled; their masks all true -- the policy
        never masks images). The card runs one sequence a compose, so the first batch
        item's rows are written to the Image's prefix, rope and mask areas on `backend`
        (slice 0). Returns (L, pad, att, pos) -- the row count, the pads, the kinds and
        the positions (the reference's, and the kernel run's)."""
        s, im, cfg = self.im.spec, self.im, self.im.cfg
        f32 = np.float32
        L = sum(x.shape[1] for x in images) + s.lang_len + 1
        # the card's rows are the projections' K: hidden padded to whole chunks (zero beyond)
        rows = np.zeros((L, im.hp), f32)
        pad = np.zeros(L, bool)
        att = np.zeros(L, np.int64)
        at = 0
        for x in images:
            n = x.shape[1]
            rows[at:at + n, :s.hidden] = x[0] * f32(np.sqrt(1.0 * s.hidden))
            pad[at:at + n] = True
            at += n
        lang = W["vlm.model.text_model.embed_tokens.weight"][np.asarray(lang_tokens, np.int64)]
        rows[at:at + s.lang_len, :s.hidden] = lang[0] * f32(np.sqrt(1.0 * s.hidden))
        pad[at:at + s.lang_len] = np.asarray(lang_pad, bool)[0]
        att[at:at + s.lang_len] = 0
        at += s.lang_len
        rows[at, :s.hidden] = linear(np.asarray(state, f32), W["state_proj.weight"],
                                     W["state_proj.bias"])[0]
        pad[at] = True
        att[at] = 1
        pos = np.cumsum(pad.astype(np.int64)) - 1

        # the RoPE rows (lerobot's apply_rope: the pairs (2i, 2i + d/2), wavelength 10000)
        d2 = s.head // 2
        timescale = ROPE_WAVELENGTH ** ((2.0 / s.head) * np.arange(d2, dtype=np.float64))

        def rope_rows(positions):
            rad = np.asarray(positions, np.float64)[:, None] / timescale[None, :]
            return np.concatenate([np.cos(rad), np.sin(rad)], axis=1).astype(f32)

        rope = rope_rows(pos)

        # the additive mask tiles: -0 where the key counts, -inf where not (Additive's).
        # The area holds the query groups of MCOLS rows x the cache's key blocks of
        # ATTN_BLOCK (tile (g, b) at mask + (g * nb + b) * MCOLS * (ATTN_BLOCK + 1)); the
        # groups and blocks past the row count stay -inf (never queried, no keys).
        m2 = make_att_2d_masks(pad[None], att[None])[0]          # [L, L] bool
        mc, nb = cfg.MCOLS, -(-im.cap // ATTN_BLOCK)
        ng = -(-im.rows // mc)
        tiles = np.full((ng, nb, mc, ATTN_BLOCK + 1), np.float32(-np.inf), f32)
        for g in range(-(-L // mc)):
            for r in range(mc):
                i = g * mc + r
                if i < L:
                    for b in range(nb):                      # the key block's own entries
                        lo, hi = b * ATTN_BLOCK, min(L, (b + 1) * ATTN_BLOCK)
                        if hi > lo:
                            tiles[g, b, r, :hi - lo] = np.where(m2[i, lo:hi], -0.0,
                                                                np.float32(-np.inf))
        tiles[..., ATTN_BLOCK] = 0.0                     # (the tiles' pad word)

        # the expert's masks: the suffix's rows see the prefix's pads and the chunk's rows up
        # to their own (causal), the cross layers' only the prefix's pads. The suffix's RoPE
        # rows are at the positions after the prefix's (P + r, the reference's
        # `prefix_offsets + cumsum - 1`), the cross layers' q at 0 .. chunk-1.
        P, ch = int(pad.sum()), s.chunk
        keep = np.zeros((ch, L + ch), bool)
        keep[:, :L] = pad[None, :]
        keep[:, L:] = np.arange(ch)[None, :] <= np.arange(ch)[:, None]
        sm = np.full((sg := -(-ch // mc), nb, mc, ATTN_BLOCK + 1), np.float32(-np.inf), f32)
        for g in range(sg):
            for i in range(mc):
                r = g * mc + i
                if r < ch:
                    for b in range(nb):
                        lo, hi = b * ATTN_BLOCK, min(L + ch, (b + 1) * ATTN_BLOCK)
                        if hi > lo:
                            sm[g, b, i, :hi - lo] = np.where(keep[r, lo:hi], -0.0,
                                                             np.float32(-np.inf))
        sm[..., ATTN_BLOCK] = 0.0
        cm = np.full((nb, mc, ATTN_BLOCK + 1), np.float32(-np.inf), f32)
        for b in range(nb):
            lo, hi = b * ATTN_BLOCK, min(L, (b + 1) * ATTN_BLOCK)
            if hi > lo:
                cm[b, :, :hi - lo] = np.where(pad[lo:hi], -0.0, np.float32(-np.inf))
        cm[..., ATTN_BLOCK] = 0.0

        backend.write(0, im.io["prefix"], rows)
        backend.write(0, im.io["rope"], rope)
        backend.write(0, im.io["mask"], tiles.reshape(-1))
        backend.write(0, im.io["smask"], sm.reshape(-1))
        backend.write(0, im.io["cmask"], cm.reshape(-1))
        backend.write(0, im.io["srope"], rope_rows(P + np.arange(ch)))
        backend.write(0, im.io["qrope"], rope_rows(np.arange(ch)))
        return L, pad, att, pos


# ---- the card's runs ------------------------------------------------------------------

def _run(backend, prog, ra, vals):
    """One program's run on any backend: with its run args (the ISA simulator's run) or the
    board's start + wait (its run takes no args, its start them)."""
    from ..compiler import arg_words
    args = arg_words(ra, vals)
    if any(args):
        return backend.run(prog, args=args)
    start = getattr(backend, "start", None)
    if start is not None:
        start(prog, args=args)
        return backend.wait()
    return backend.run(prog)


# ---- the text stack's prefix run ------------------------------------------------------

def _prefix_norm(x, g, eps: float, width: int):
    """The QACT operand of RMSNorm(x) with the loaded gain tile g: x's rows are the card's
    padded width (the projections' K), the norm over the first `width` columns -- the pad
    columns are 0 -- and the gain padded with zeros, so the operand's K is whole D blocks."""
    gp = ol.zeros([x.cols])
    gp[:width].set(g)
    ss = ol.sumsq(x[:, :width])
    return ol.quantize(x, rscale=ol.rsqrt(ss * (1.0 / width) + eps), cscale=gp)


def _area_rope(desc, r0, n: int):
    """The rows [r0, r0 + n) of a host-written RoPE area as the (cos, sin) tiles (lerobot's
    halves, the first and second half of each row)."""
    t = desc[r0:r0 + n, :]
    half = t.shape[1] // 2
    return ol.load(t[:, :half]), ol.load(t[:, half:])


def _pad_cols(x, width: int):
    """x's rows widened to `width` columns with zeros (the MM's K is whole D blocks)."""
    if x.cols == width:
        return x
    out = ol.zeros([x.rows, width])
    out[:, :x.cols].set(x)
    return out


def _attend_group(lw, q, c, sn, seq, v, n: int):
    """A group's n rows through the attention: q [n, heads*head] RoPE'd at the (c, sn) rows,
    every query head against its KV head's cache `lw.kv` (the span `seq`), the outputs
    [n, heads*head]."""
    s = v.spec
    d, nq, G = s.head, s.heads, s.heads // s.kv_heads
    scale = ol.LOG2E / math.sqrt(d)
    o = ol.empty([n, nq * d])

    def queries(h):
        """Query head h of the group's rows, RoPE'd and padded to the card's head."""
        def emit():
            return _rope_rows_padded(q[:, h * d:(h + 1) * d], c, sn)
        return emit

    def emit(i, acc, l):
        o[:, i * d:(i + 1) * d].set(acc * ol.recip(l)[:, None])

    _attend_heads([queries(h) for h in range(nq)], lw.kv, [h // G for h in range(nq)],
                  [seq] * nq, v.block, scale, depth=ATTN_DEPTH, emit=emit)
    return o


def _prefix_blocks(v, r0, L: int):
    """A mask group's attention span: the prefix's L keys in blocks of ATTN_BLOCK, each block
    carrying the group's additive tile (Prefix.compose's: the group of MCOLS query rows' mask
    rows, -0/-inf). A block's length is whole D blocks (the MM's K), ending at the cache's
    cap; the keys past L are all -inf in the tiles and weigh nothing."""
    cfg, cap, B = v.im.cfg, v.im.cap, v.block
    D, mc = cfg.D, cfg.MCOLS
    nb = -(-cap // B)
    g = Affine.of(r0).div_exact(mc)               # the mask group's index
    used = -(-L // B)
    items = []
    for b in range(used):
        t0 = b * B
        n = min(B, cap - t0)
        if b == used - 1:                          # (the last block's keys)
            n = min(n, -(-(L - t0) // D) * D)
        addr = Affine.of(v.mask.base) + (g * nb + b) * (mc * (B + 1) * 4)
        items.append((t0, n, Additive(addr, B)))
    return Blocks(items)


@ol.jit
def prefix_kv(v, lw, L: int):
    """The prefix stack's K/V pass of one layer: every row's K (RoPE'd at the host's rows) and
    V appended to the layer's cache, a mask group of MCOLS rows at a time. The whole cache
    fills before any row attends: the prefix's attention is bidirectional."""
    s, im = v.spec, v.im
    d, eps = s.head, s.eps
    g_in = ol.load(lw.g_in)

    xk = getattr(lw, "xk", None)                   # (the expert's cross layer's input)

    def body(r0, n):
        x = ol.load(v.prefix[r0:r0 + n, :])
        xs = _prefix_norm(x, g_in, eps, v.H)
        k = ol.dot(xs, lw.wk)                      # [n, kv_heads*d]
        vv = ol.dot(xs, lw.wv)
        del xs
        c, sn = _area_rope(v.rope, r0, n)
        for j in range(s.kv_heads):
            kj = _rope_rows_padded(k[:, j * d:(j + 1) * d], c, sn)
            vj = _padded(vv[:, j * d:(j + 1) * d])
            vit_append(lw.kv, j, r0, kj, vj)
            if xk is not None:                     # (fp32, as the cross layer re-projects it)
                ol.store(xk[r0:r0 + n, j * d:(j + 1) * d], kj[:, :d])
                ol.store(lw.xv[r0:r0 + n, j * d:(j + 1) * d], vj[:, :d])
            del kj, vj
    row_groups(L, im.cfg.MCOLS, body)


@ol.jit
def prefix_layer(v, lw, L: int):
    """The prefix stack's layer: q at the host's RoPE rows, the attention over the layer's
    whole cache (the prefix-LM mask's additive tiles), o_proj into the residual, then the
    SwiGLU MLP -- a mask group at a time, the residual read from and written back to the
    prefix area (a group's rows are its own: the groups do not overlap)."""
    s, im = v.spec, v.im
    d, H = s.head, v.H
    eps = s.eps
    g_in, g_post = ol.load(lw.g_in), ol.load(lw.g_post)

    def body(r0, n):
        x = ol.load(v.prefix[r0:r0 + n, :])
        xs = _prefix_norm(x, g_in, eps, H)
        q = ol.dot(xs, lw.wq)                      # [n, heads*d]
        del xs
        c, sn = _area_rope(v.rope, r0, n)
        o = _attend_group(lw, q, c, sn, _prefix_blocks(v, r0, L), v, n)
        del q, c, sn
        y = ol.dot(ol.quantize(_pad_cols(o, lw.wo.shape[1]), free=True), lw.wo)
        x[:, :H].set(x[:, :H] + y)
        del y
        y2 = swiglu_down(_prefix_norm(x, g_post, eps, H), lw.wg, lw.wu, lw.wd)
        x[:, :H].set(x[:, :H] + y2)
        del y2
        ol.store(v.prefix[r0:r0 + n, :], x)
    row_groups(L, im.cfg.MCOLS, body)


class TextStack:
    """The text stack's prefix run on the card: the host's prefix rows (Prefix.compose)
    through the spec's layers, each layer's K/V pass before its rows' attention (the prefix's
    attention is bidirectional: every row reads every key, the kinds' mask the additive
    tiles). The residual rows stay in the prefix area between layers -- a mask group reads
    and writes its own rows -- so the run needs no other work area. What the expert reads is
    the cache (the forward's final norm and lm_head are not this stage's). A run needs the
    cache's cap a whole D block multiple and `L <= cap`."""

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
        s, im, mc = self.im.spec, self.im, self.im.cfg.MCOLS
        B = ATTN_BLOCK
        ng, nb = -(-im.rows // mc), -(-im.cap // B)
        return SimpleNamespace(
            spec=s, im=im, H=s.hidden, hp=im.hp, block=B,
            prefix=_tdesc(im.io["prefix"], (im.rows, im.hp)),
            rope=_tdesc(im.io["rope"], (im.rows, s.head)),
            mask=_tdesc(im.io["mask"], (ng * nb * mc, B + 1)))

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

def _suffix_blocks(v, r0, upto: int, cross: bool):
    """A suffix group's attention span: the cache's keys [0, upto) in blocks of ATTN_BLOCK,
    each with the group's additive tile -- the suffix's mask (the prefix's pads and the
    chunk's causal rows) or, for a cross layer, the prefix-only one (one tile a block). A
    block's length is whole D blocks; the keys past `upto` are -inf in the tiles."""
    cfg, cap, B = v.im.cfg, v.im.cap, v.block
    D, mc = cfg.D, cfg.MCOLS
    nb = -(-cap // B)
    used = -(-upto // B)
    items = []
    for b in range(used):
        t0 = b * B
        n = min(B, cap - t0)
        if b == used - 1:
            n = min(n, -(-(upto - t0) // D) * D)
        if cross:
            addr = Affine.of(v.cmask.base) + b * (mc * (B + 1) * 4)
        else:
            g = Affine.of(r0).div_exact(mc)
            addr = Affine.of(v.smask.base) + (g * nb + b) * (mc * (B + 1) * 4)
        items.append((t0, n, Additive(addr, B)))
    return Blocks(items)


@ol.jit
def suffix_embed(v, lw, L: int):
    """The chunk's rows from the flow's x: action_in_proj(x_t) with its bias, the step's time
    row broadcast beside it, then action_time_mlp_in / silu / out (their biases too) -> the
    expert's input rows."""
    s, im = v.spec, v.im
    E, he, K, mc = s.expert_hidden, v.he, lw.mlp_in.shape[1], im.cfg.MCOLS
    tin = ol.load(v.time)[:E]
    b_in, b_mi, b_mo = ol.load(lw.action_in_b), ol.load(lw.mlp_in_b), ol.load(lw.mlp_out_b)

    def body(r0, n):
        a = ol.dot(ol.quantize(ol.load(v.x_t[r0:r0 + n, :]), free=True), lw.action_in)
        z = ol.zeros([n, K])
        z[:, :E].set(a + b_in[None, :])
        z[:, E:2 * E].set(tin[None, :])
        del a
        h = _silu(ol.dot(ol.quantize(z, free=True), lw.mlp_in) + b_mi[None, :])
        y = ol.dot(ol.quantize(_pad_cols(h, he), free=True), lw.mlp_out) + b_mo[None, :]
        ol.store(v.chunk[r0:r0 + n, :], _pad_cols(y, he))
    row_groups(s.chunk, mc, body)


def _expert_tail(x, lw, v, g_post, o):
    """The layer's tail: o_proj into the residual, then the SwiGLU MLP (x is the chunk area's
    group of rows: the expert's E columns and zero padding)."""
    s = v.spec
    E = s.expert_hidden
    y = ol.dot(ol.quantize(_pad_cols(o, lw.wo.shape[1]), free=True), lw.wo)
    x[:, :E].set(x[:, :E] + y)
    del y
    y2 = swiglu_down(_prefix_norm(x, g_post, s.eps, E), lw.wg, lw.wu, lw.wd)
    x[:, :E].set(x[:, :E] + y2)


@ol.jit
def expert_self(v, lw, L: int):
    """An expert self layer over the chunk's rows: q/k/v at the suffix's positions (K and V
    appended to the VLM layer's cache after its prefix rows), the attention over the prefix
    and the chunk's causal rows (the suffix mask's tiles), o_proj and the MLP."""
    s, im = v.spec, v.im
    d, E, eps, mc = s.head, s.expert_hidden, s.eps, im.cfg.MCOLS
    g_in, g_post = ol.load(lw.g_in), ol.load(lw.g_post)

    def body(r0, n):
        x = ol.load(v.chunk[r0:r0 + n, :])
        xs = _prefix_norm(x, g_in, eps, E)
        k = ol.dot(xs, lw.wk)
        vv = ol.dot(xs, lw.wv)
        q = ol.dot(xs, lw.wq)                      # [n, heads*d]
        del xs
        c, sn = _area_rope(v.srope, r0, n)
        for j in range(s.kv_heads):
            kj = _rope_rows_padded(k[:, j * d:(j + 1) * d], c, sn)
            vj = _padded(vv[:, j * d:(j + 1) * d])
            vit_append(lw.kv, j, L + r0, kj, vj)
            del kj, vj
        del k, vv
        o = _attend_group(lw, q, c, sn, _suffix_blocks(v, r0, L + s.chunk, False), v, n)
        del q, c, sn
        _expert_tail(x, lw, v, g_post, o)
        ol.store(v.chunk[r0:r0 + n, :], x)
    row_groups(s.chunk, mc, body)


@ol.jit
def expert_cross(v, lw, L: int):
    """An expert cross layer over the chunk's rows: q at the suffix's re-zeroed positions
    (0 .. chunk-1), the attention over the prefix's cache, which this layer's own k/v_proj
    re-projected (cross_prep), then o_proj and the MLP (no K/V of its own)."""
    s, im = v.spec, v.im
    d, E, eps, mc = s.head, s.expert_hidden, s.eps, im.cfg.MCOLS
    g_in, g_post = ol.load(lw.g_in), ol.load(lw.g_post)

    def body(r0, n):
        x = ol.load(v.chunk[r0:r0 + n, :])
        xs = _prefix_norm(x, g_in, eps, E)
        q = ol.dot(xs, lw.wq)
        del xs
        c, sn = _area_rope(v.qrope, r0, n)
        o = _attend_group(lw, q, c, sn, _suffix_blocks(v, r0, L, True), v, n)
        del q, c, sn
        _expert_tail(x, lw, v, g_post, o)
        ol.store(v.chunk[r0:r0 + n, :], x)
    row_groups(s.chunk, mc, body)


@ol.jit
def cross_prep(v, lw, L: int):
    """A cross layer's K/V: the prefix's fp32 K/V rows re-projected by the layer's own
    k_proj / v_proj, written over the layer's cache (int8: what its attention reads). Step
    invariant (the prefix's K/V are), so once a prefix."""
    s, im = v.spec, v.im
    d, nk, mc = s.head, s.kv_heads * s.head, im.cfg.MCOLS

    def body(r0, n):
        outs = []
        for w, src in ((lw.cross_kv[0], lw.xk), (lw.cross_kv[1], lw.xv)):
            zp = ol.zeros([n, w.shape[1]])
            zp[:, :nk].set(ol.load(src[r0:r0 + n, :]))
            outs.append(ol.dot(ol.quantize(zp, free=True), w))
        yk, yv = outs
        for j in range(s.kv_heads):
            kj = _padded(yk[:, j * d:(j + 1) * d])
            vj = _padded(yv[:, j * d:(j + 1) * d])
            vit_append(lw.kv, j, r0, kj, vj)
            del kj, vj
    row_groups(L, mc, body)


@ol.jit
def expert_head(v, lw, L: int):
    """The chunk's rows through the expert's last norm and action_out_proj (the flow's
    velocity v_t, stored to v.act) and the Euler update x_t += dt * v_t."""
    s, im = v.spec, v.im
    E, A, mc, dt = s.expert_hidden, s.action_dim, im.cfg.MCOLS, -1.0 / s.steps
    gn, b_out = ol.load(lw.norm), ol.load(lw.action_out_b)

    def body(r0, n):
        x = ol.load(v.chunk[r0:r0 + n, :])
        y = ol.dot(_prefix_norm(x, gn, s.eps, E), lw.action_out) + b_out[None, :]   # [n, A]
        ol.store(v.act[r0:r0 + n, :], y)
        xt = ol.load(v.x_t[r0:r0 + n, :])
        xt[:, :A].set(xt[:, :A] + y * dt)
        ol.store(v.x_t[r0:r0 + n, :], xt)
    row_groups(s.chunk, mc, body)


class Expert:
    """The action expert's denoising on the card (`Reference.denoise_step`): the chunk's rows
    from the flow's x (suffix_embed), the spec's layers over the prefix's cache -- the self
    ones append the chunk's own K/V after the prefix's rows and attend both (the suffix
    mask's tiles), the cross ones attend the prefix's K/V re-projected by their own k/v_proj
    -- then the last norm, action_out_proj and the Euler update. The cross layers'
    re-projected K/V are step invariant: `prepare` writes them once a prefix (cross_prep,
    over the int8 cache the text stack filled: the fp32 copies are its input). `sample` runs
    the flow's steps (`euler`: t from 1 down by 1/steps) and returns the chunk."""

    def __init__(self, im: Image):
        self.im = im
        self._prog, self._prep = {}, {}

    def check(self, L: int) -> None:
        s, im = self.im.spec, self.im
        if s.chunk > im.rows:
            raise ValueError(f"the chunk's {s.chunk} rows exceed the image's {im.rows}")
        if L + s.chunk > im.cap:
            raise ValueError(f"the prefix's {L} rows and the chunk's {s.chunk} exceed the "
                             f"cache's {im.cap}")

    def descriptors(self) -> SimpleNamespace:
        """The phases' `v`: the chunk's rows, the flow's x and actions, the time row, the
        suffix and cross masks and RoPE rows."""
        s, im, mc = self.im.spec, self.im, self.im.cfg.MCOLS
        B, nb = ATTN_BLOCK, -(-self.im.cap // ATTN_BLOCK)
        sg = -(-s.chunk // mc)
        return SimpleNamespace(
            spec=s, im=im, he=im.he, ha=im.ha, block=B,
            x_t=_tdesc(im.io["x_t"], (s.chunk, im.ha)),
            chunk=_tdesc(im.io["chunk"], (s.chunk, im.he)),
            time=_tdesc(im.io["time"], (im.he,)),
            act=_tdesc(im.io["act"], (s.chunk, s.action_dim)),
            srope=_tdesc(im.io["srope"], (s.chunk, s.head)),
            qrope=_tdesc(im.io["qrope"], (s.chunk, s.head)),
            smask=_tdesc(im.io["smask"], (sg * nb * mc, B + 1)),
            cmask=_tdesc(im.io["cmask"], (nb * mc, B + 1)))

    def _wrap(self):
        """The wrapper's projections (the suffix's and the readout's)."""
        d = self.im.descriptors()
        return SimpleNamespace(action_in=d.q("action_in_proj.weight"),
                               action_in_b=d.t("action_in_proj.bias"),
                               mlp_in=d.q("action_time_mlp_in.weight"),
                               mlp_in_b=d.t("action_time_mlp_in.bias"),
                               mlp_out=d.q("action_time_mlp_out.weight"),
                               mlp_out_b=d.t("action_time_mlp_out.bias"),
                               action_out=d.q("action_out_proj.weight"),
                               action_out_b=d.t("action_out_proj.bias"),
                               norm=d.expert_layer(0).norm)

    def _layer(self, li: int):
        """VLM layer li's expert weights and cache (an expert layer serves each of its
        `multiple_of` VLM layers' caches)."""
        return self.im.descriptors().expert_layer(li // self.im.spec.multiple_of, li)

    def prepare(self, backend, L: int) -> None:
        """The cross layers' re-projected K/V into their caches (once a prefix)."""
        progs = self._prep.get(L)
        if progs is None:
            v = self.descriptors()
            progs = self._prep[L] = []
            for li in self.im.cross_layers:
                b = cross_prep.trace(self.im.cfg, 0, {"v": v, "lw": self._layer(li), "L": L})
                progs.append(([b.finish()], list(b.run_args)))
        for prog, ra in progs:
            _run(backend, prog, ra, {})

    def programs(self, L: int):
        """({name: (programs, run_args)}, the runs in order): the suffix's embedding, the
        spec's layers, the readout and the Euler update."""
        self.check(L)
        v, wrap, s = self.descriptors(), self._wrap(), self.im.spec
        steps = [("embed", suffix_embed, wrap)]
        steps += [(f"e{li}", (expert_self if s.self_attends(li) else expert_cross),
                   self._layer(li)) for li in range(s.layers)]
        steps.append(("head", expert_head, wrap))
        P, runs = {}, []
        for name, kern, lw in steps:
            b = kern.trace(self.im.cfg, 0, {"v": v, "lw": lw, "L": L})
            P[name] = ([b.finish()], list(b.run_args))
            runs.append(name)
        return P, runs

    def write_time(self, backend, time) -> None:
        """The step's time row (lerobot's sinusoidal embedding, the host's: the card has no
        sin/cos) into the time area, zeros to the padded width."""
        s = self.im.spec
        row = np.zeros(self.im.he, np.float32)
        row[:s.expert_hidden] = time_embedding(np.asarray([time], np.float64), s.expert_hidden,
                                               s.min_period, s.max_period)[0, 0]
        backend.write(0, self.im.io["time"], row)

    def denoise(self, backend, L: int, time) -> None:
        """One flow step's velocity (denoise_step): the time row, the suffix, every layer and
        the readout, which also takes x_t to x_t + dt * v."""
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


# ---- the host's image preprocessing ---------------------------------------------------

def resize_with_pad(img: np.ndarray, height: int, width: int, pad_value: float = 0.0) -> np.ndarray:
    """lerobot's resize_with_pad (policies/common/vla_utils.py, the smolvla/xvla convention),
    numpy: [c, h, w] fp32 to [c, height, width], the aspect kept (ratio = max of the two,
    bilinear at align_corners=False's half-pixel centers) and the resized image padded LEFT
    and TOP with `pad_value` (openpi's centered variant is another function)."""
    c, h, w = img.shape
    if h == height and w == width:
        return np.asarray(img, np.float32)
    ratio = max(w / width, h / height)
    rh, rw = int(h / ratio), int(w / ratio)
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
    pad_h, pad_w = height - rh, width - rw
    if pad_h or pad_w:
        padded = np.full((c, height, width), np.float32(pad_value), np.float32)
        padded[:, pad_h:, pad_w:] = out               # (the LEFT and TOP padding)
        out = padded
    return out.astype(np.float32)


def prepare_images(images, size) -> list:
    """The policy's prepare_images: each camera's pixels ([b, c, h, w] or [c, h, w]; fp32
    [0, 1] or uint8, divided by 255) resized with padding to `size` (the policy's
    `resize_imgs_with_padding`), then [0, 1] -> [-1, 1] (the SigLIP range the policy asks
    for). Returns one [c, height, width] fp32 tensor a camera, the batch's first item."""
    out = []
    for im in images:
        x = np.asarray(im, np.float32)
        if x.ndim == 4:
            x = x[0]
        if np.issubdtype(np.asarray(im).dtype, np.integer):
            x = x / np.float32(255.0)
        h, w = x.shape[-2:]
        if (h, w) != tuple(size):
            x = resize_with_pad(x, size[0], size[1])
        out.append(x * np.float32(2.0) - np.float32(1.0))
    return out


class Policy:
    """The policy on the card: one observation in, a chunk of actions out (docs/smolvla.md 7)
    -- the host's preprocessing, the tower and connector per camera (Vision.encode), the
    prefix's composition and text stack, the expert's cross layers' re-projection (once a
    prefix length) and the flow's `steps` Euler steps. The card runs one sequence an
    observation (the batch's first item), so everything the batch holds beyond it is the
    caller's. The language tokens (and their pads), the state and the images' pixels are the
    lerobot processor pipeline's (tokenizer, the state's normalization, ToFloatImage) --
    what the model's math reads; the noise is the flow's x at time 1 (None: a fresh standard
    normal)."""

    def __init__(self, im: Image, backend, W: dict, resize: tuple = (512, 512), seed: int = 0):
        if im.vision is None:
            raise ValueError("the image has no vision side (Spec.image's vision)")
        self.im, self.backend, self.W = im, backend, W
        self.resize, self.rng = tuple(resize), np.random.default_rng(seed)
        self.stack, self.expert, self.vision = TextStack(im), Expert(im), Vision(im)
        self.prepared = None                    # (L) the cross layers' re-projection's

    def actions(self, lang_tokens, lang_pad, state, images, noise=None, steps=None):
        """The observation: `lang_tokens` [1, lang_len], `lang_pad` [1, lang_len] (True where
        the token counts), `state` [1, state_dim] (the processor's normalized), `images` the
        cameras' pixel arrays [1, c, h, w] (uint8 or fp32 [0, 1]). Returns the chunk
        [chunk, action_dim]."""
        s, be = self.im.spec, self.backend
        imgs = [self.vision.encode(be, *self.camera(x))[None] for x in images]
        L, pad, att, pos = Prefix(self.im).compose(be, self.W, lang_tokens, lang_pad, state,
                                                  imgs)
        self.stack.run(be, L)
        if self.prepared != L:                  # (the prefix length changed)
            self.expert.prepare(be, L)
            self.prepared = L
        if noise is None:
            noise = self.rng.standard_normal((s.chunk, s.action_dim)).astype(np.float32)
        return self.expert.sample(be, L, noise, steps)

    def camera(self, img) -> tuple:
        """One camera's pixels (uint8 or fp32 [0, 1]) to the tower's patch rows (a grid's
        raster order, the window order (c, kh, kw) a row -- the reference's
        `embeddings`' transpose) and its (h, w) in patches."""
        vs = self.im.vision
        x = prepare_images([img], self.resize)[0]
        hp, wp = x.shape[-2] // vs.patch, x.shape[-1] // vs.patch
        P = x.reshape(3, hp, vs.patch, wp, vs.patch).transpose(1, 3, 0, 2, 4) \
            .reshape(-1, 3 * vs.patch ** 2)
        return P, (hp, wp)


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
    lerobot's select_action: `n_action_steps` of a chunk's head an observation (the bicmol
    policy's is its chunk_size, so an observation a chunk), the chunk re-run when the queue
    empties. The programs compile once -- the drivers cache them by the prefix's length and
    the crops' patch count, both fixed by the deployment (the resize target and the
    language's padding)."""

    def __init__(self, im: Image, backend, W: dict, resize: tuple = (512, 512),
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

    def select_action(self, lang_tokens, lang_pad, state, images) -> np.ndarray:
        """One action of the observation (lerobot's select_action): the queue's head, the
        policy's runs (a whole chunk) when it is empty. Returns [action_dim]."""
        if not self.queue:
            self.queue = list(self._chunk(lang_tokens, lang_pad, state, images)[:self.n])
        return self.queue.pop(0)

    def predict_action_chunk(self, lang_tokens, lang_pad, state, images) -> np.ndarray:
        """The whole chunk (lerobot's predict_action_chunk), the queue refilled."""
        self.queue = list(self._chunk(lang_tokens, lang_pad, state, images))
        return np.asarray(self.queue)

    def _chunk(self, lang_tokens, lang_pad, state, images):
        """The policy's chunk, its runs counted (the engine's stats)."""
        import time
        t, before = time.time(), len(self.counting.stats)
        out = self.policy.actions(lang_tokens, lang_pad, state, images)
        self.seconds += time.time() - t
        self.runs.append(len(self.counting.stats) - before)
        return out


def apply_rope(x, positions, max_wavelength=ROPE_WAVELENGTH):
    """lerobot's apply_rope: x [B, L, H, D], positions [B, L] (or [B, L, 1]); frequency i at
    the position channels 2i and 2i + D/2 (the halves lerobot splits), wavelength 10_000."""
    d = x.shape[-1]
    d2 = d // 2
    freq_exponents = (2.0 / d) * np.arange(d2, dtype=np.float32)
    timescale = max_wavelength ** freq_exponents                            # [d2]
    radians = positions.astype(np.float32)[..., None, None] / timescale[None, None, None, :]
    sin, cos = np.sin(radians), np.cos(radians)                             # [B, L, 1, d2]
    x1, x2 = x[..., :d2], x[..., d2:]
    res = np.empty_like(x)
    res[..., :d2] = x1 * cos - x2 * sin
    res[..., d2:] = x2 * cos + x1 * sin
    return res


def make_att_2d_masks(pad_masks, att_masks):
    """lerobot's make_att_2d_masks (big_vision's): [B, Lq, Lk] True where the query i
    attends the key j: pad[j] holds and the kinds' cumsum does not decrease along i -> j."""
    cumsum = np.cumsum(np.asarray(att_masks, np.int64), axis=1)
    att = cumsum[:, None, :] <= cumsum[:, :, None]
    pad = pad_masks[:, None, :] & pad_masks[:, :, None]
    return att & pad


def attend(q, k, v, mask, head: int):
    """The reference's eager attention over q [B, Lq, H, d] and k/v [B, Lk, Hkv, d]: the
    scores' float32 softmax of `head^-0.5 * qk`, masked scores BIG_NEG, one v-head group."""
    b, lq, nh, d = q.shape
    nkv = k.shape[2]
    group = nh // nkv
    if group != 1:
        k = np.repeat(k, group, axis=2)
        v = np.repeat(v, group, axis=2)
    scores = np.einsum("blhd,bmhd->bhlm", q.astype(np.float32), k.astype(np.float32)) \
        * np.float32(head ** -0.5)
    scores = np.where(mask[:, None].astype(bool), scores, BIG_NEG)
    probs = np.exp(scores - scores.max(-1, keepdims=True), dtype=np.float64)
    probs = probs / probs.sum(-1, keepdims=True)
    out = np.einsum("bhlm,bmhd->blhd", probs.astype(np.float32), v.astype(np.float32))
    return out.reshape(b, lq, nh * d)


def time_embedding(time, dimension, min_period, max_period):
    """lerobot's create_sinusoidal_pos_embedding: the periods `min_period *
    (max_period / min_period) ^ linspace(0, 1, dimension/2)` in float64, sin then cos, fp32."""
    assert dimension % 2 == 0, "the time embedding's dimension is even"
    fraction = np.linspace(0.0, 1.0, dimension // 2, dtype=np.float64)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = np.asarray(time, np.float64)[:, None, None] * scaling_factor    # [B, 1, d2]
    return np.concatenate([np.sin(sin_input), np.cos(sin_input)], axis=-1).astype(np.float32)


def euler(denoise, noise, steps):
    """lerobot's euler_integrate under NOISE_AT_ONE without RTC: `dt = -1/steps`, the step
    k at time `1.0 + k * dt` (a python float into a float32 vector), the update
    `x <- x + dt * v`. denoise(x, time) gives v_t [B, ...]."""
    x = np.array(noise, np.float32, copy=True)
    dt = -1.0 / steps
    for k in range(steps):
        t = np.full(x.shape[0], np.float32(1.0 + k * dt), np.float32)
        x = x + np.float32(dt) * denoise(x, t)
    return x


class Reference:
    """The numpy fp32 SmolVLA inference: a prefix run's cache, a denoising step over it and
    the flow's Euler steps.

    Weights' names (all float32; `from_hf` composes: the VLM's checkpoint first, the
    policy's `model.*` keys over it):
    - `vlm.model.text_model.layers.{i}.self_attn.{q,k,v,o}_proj.weight` and the layer's
      norms and `mlp.{gate,up,down}_proj.weight`, `vlm.model.text_model.norm.weight` and
      `vlm.model.text_model.embed_tokens.weight` -- the SmolVLM2's text stack;
    - `vlm_with_expert.lm_expert.layers.{i}.self_attn.{q,k,v,o}_proj.weight` and the
      layer's norms and MLPs, `vlm_with_expert.lm_expert.norm.weight` -- the expert;
    - `state_proj`, `action_in_proj`, `action_out_proj`, `action_time_mlp_in/out`,
      weights and biases -- the wrapper's projections.
    """

    def __init__(self, spec: Spec, weights: dict[str, np.ndarray]):
        self.spec = spec
        self.w = weights

    @classmethod
    def from_hf(cls, policy_dir, vlm_dir=None) -> "Reference":
        """A lerobot policy directory over its VLM's checkpoint directory (the policy
        config's `vlm_model_name`'s hub cache snapshot by default)."""
        return cls(Spec.from_hf(policy_dir, vlm_dir), load_weights(policy_dir, vlm_dir))

    def embed_prefix(self, lang_tokens, lang_pad_mask, state, images=None, image_masks=None):
        """lerobot's embed_prefix in numpy: each image's embeddings first (`images`: a list
        of [B, N_i, hidden] numpy arrays, the vision stage's output, lerobot's `* sqrt(x)`),
        their tokens kind 0 with `image_masks` per [B] given; then the language tokens'
        embedding rows times sqrt(hidden), kind 0 with `lang_pad_mask`; then the state
        through `state_proj`, one token, kind 1. Returns (embs [B, L, hidden],
        pad [B, L] bool, att [L] int)."""
        s = self.spec
        embs, pad, att = [], [], []
        if images is not None:
            if image_masks is None:
                image_masks = [np.ones(im.shape[0], bool) for im in images]
            for im, m in zip(images, image_masks, strict=False):
                embs.append(im * np.float32(np.sqrt(1.0 * im.shape[-1])))
                pad.append(np.tile(np.asarray(m, bool)[:, None], (1, im.shape[1])))
                att.append(np.zeros(im.shape[1], np.int64))
        lang = self.w["vlm.model.text_model.embed_tokens.weight"][np.asarray(lang_tokens, np.int64)]
        lang = lang * np.float32(np.sqrt(1.0 * s.hidden))
        embs.append(lang)
        pad.append(np.asarray(lang_pad_mask, bool))
        att.append(np.zeros(s.lang_len, np.int64))
        st = linear(np.asarray(state, np.float32), self.w["state_proj.weight"],
                    self.w["state_proj.bias"])
        embs.append(st[:, None])
        pad.append(np.ones((st.shape[0], 1), bool))
        att.append(np.ones(1, np.int64))
        return np.concatenate(embs, axis=1), np.concatenate(pad, axis=1), np.concatenate(att, axis=0)

    def prefix(self, embs, pad, att):
        """The prefix's runs over the embeddings (`embed_prefix`'s outputs): the stack's
        layers, each a forward_attn_layer of the VLM alone (the expert's hidden of None),
        lerobot's prefill. Returns (cache, pos): the cache a list of per-layer (key, value)
        [B, L, kv_heads, head] -- the keys post-RoPE --, `pos` the position ids [B, L]."""
        b, length, _ = embs.shape
        pos = np.cumsum(pad.astype(np.int64), axis=1) - 1
        masks = make_att_2d_masks(pad, np.broadcast_to(np.asarray(att, np.int64), (b, length)))
        cache = []
        for i in range(self.spec.layers):
            n = f"vlm.model.text_model.layers.{i}"
            x = rmsnorm(embs, self.w[f"{n}.input_layernorm.weight"], self.spec.eps)
            q = linear(x, self.w[f"{n}.self_attn.q_proj.weight"]).reshape(
                b, length, self.spec.heads, self.spec.head)
            k = linear(x, self.w[f"{n}.self_attn.k_proj.weight"]).reshape(
                b, length, self.spec.kv_heads, self.spec.head)
            v = linear(x, self.w[f"{n}.self_attn.v_proj.weight"]).reshape(
                b, length, self.spec.kv_heads, self.spec.head)
            q, k = apply_rope(q, pos), apply_rope(k, pos)
            o = attend(q, k, v, masks, self.spec.head)
            o = linear(o, self.w[f"{n}.self_attn.o_proj.weight"])
            h1 = embs + o
            embs = h1 + mlp(rmsnorm(h1, self.w[f"{n}.post_attention_layernorm.weight"], self.spec.eps),
                            self.w[f"{n}.mlp.gate_proj.weight"], self.w[f"{n}.mlp.up_proj.weight"],
                            self.w[f"{n}.mlp.down_proj.weight"])
            cache.append((k, v))
        return cache, pos

    def embed_suffix(self, x_t, time):
        """lerobot's embed_suffix: the chunk's noisy actions through `action_in_proj`, each
        step's time a sinusoidal row, through the time MLP (silu in between). Returns
        (embs [B, chunk, expert_hidden], pad [B, chunk] all true)."""
        s = self.spec
        action_emb = linear(np.asarray(x_t, np.float32), self.w["action_in_proj.weight"],
                            self.w["action_in_proj.bias"])
        time_emb = time_embedding(np.asarray(time, np.float64), s.expert_hidden,
                                  s.min_period, s.max_period)                    # [B, 1, He]
        action_time = np.concatenate([action_emb, np.broadcast_to(time_emb, action_emb.shape)], axis=2)
        action_time = silu(linear(action_time, self.w["action_time_mlp_in.weight"],
                                  self.w["action_time_mlp_in.bias"]))
        action_time = linear(action_time, self.w["action_time_mlp_out.weight"],
                             self.w["action_time_mlp_out.bias"])
        return action_time, np.ones(action_time.shape[:2], bool)

    def denoise_step(self, cache, prefix_pad, x_t, time):
        """One flow step over the cache (lerobot's denoise_step's inside of
        vlm_with_expert.forward of the [None, suffix] inputs): gives v_t [B, chunk,
        action_dim]. The cache is not touched: the suffix's K/V join for lerobot's
        update and leave with its crop."""
        s = self.spec
        b, prefix_len = prefix_pad.shape
        suffix_embs, _ = self.embed_suffix(x_t, time)
        suffix_len = s.chunk
        prefix_2d = np.broadcast_to(prefix_pad[:, None, :], (b, suffix_len, prefix_len))
        suffix_2d = make_att_2d_masks(np.ones((b, suffix_len), bool),
                                      np.ones(suffix_len, np.int64)[None])
        full_mask = np.concatenate([prefix_2d, suffix_2d], axis=2)
        positions = prefix_pad.astype(np.int64).sum(-1)[:, None] \
            + np.cumsum(np.ones(suffix_len, np.int64)[None], axis=1) - 1
        cross = "cross" in s.attention_mode
        suf = suffix_embs
        for i in range(s.layers):
            e = i // s.multiple_of
            n = f"vlm_with_expert.lm_expert.layers.{e}"
            if not cross or (s.self_attn_every_n > 0 and i % s.self_attn_every_n == 0):
                x = rmsnorm(suf, self.w[f"{n}.input_layernorm.weight"], s.eps)
                q = linear(x, self.w[f"{n}.self_attn.q_proj.weight"]).reshape(
                    b, suffix_len, s.heads, s.head)
                k = linear(x, self.w[f"{n}.self_attn.k_proj.weight"]).reshape(
                    b, suffix_len, s.kv_heads, s.head)
                v = linear(x, self.w[f"{n}.self_attn.v_proj.weight"]).reshape(
                    b, suffix_len, s.kv_heads, s.head)
                q, k = apply_rope(q, positions), apply_rope(k, positions)
                pk, pv = cache[i]
                o = attend(q, np.concatenate([pk, k], axis=1),
                           np.concatenate([pv, v], axis=1), full_mask, s.head)
            else:
                x = rmsnorm(suf, self.w[f"{n}.input_layernorm.weight"], s.eps)
                q = linear(x, self.w[f"{n}.self_attn.q_proj.weight"]).reshape(
                    b, suffix_len, s.heads, s.head)
                q = apply_rope(q, positions - positions.min(axis=1, keepdims=True))
                pk, pv = cache[i]                       # the VLM's K/V re-projected
                k = linear(pk.reshape(*pk.shape[:2], -1),
                           self.w[f"{n}.self_attn.k_proj.weight"]).reshape(
                    b, prefix_len, s.kv_heads, s.head)
                v = linear(pv.reshape(*pv.shape[:2], -1),
                           self.w[f"{n}.self_attn.v_proj.weight"]).reshape(
                    b, prefix_len, s.kv_heads, s.head)
                o = attend(q, k, v, prefix_2d, s.head)
            o = linear(o, self.w[f"{n}.self_attn.o_proj.weight"])
            h1 = suf + o
            suf = h1 + mlp(rmsnorm(h1, self.w[f"{n}.post_attention_layernorm.weight"], s.eps),
                           self.w[f"{n}.mlp.gate_proj.weight"], self.w[f"{n}.mlp.up_proj.weight"],
                           self.w[f"{n}.mlp.down_proj.weight"])
        suf = rmsnorm(suf, self.w["vlm_with_expert.lm_expert.norm.weight"], s.eps)[:, -s.chunk:]
        return linear(suf.astype(np.float32), self.w["action_out_proj.weight"],
                      self.w["action_out_proj.bias"])

    def sample_actions(self, prefix_embs, prefix_pad, prefix_att, noise, steps=None):
        """VLAFlowMatching.sample_actions in numpy: the prefix's runs fill the cache, then
        `euler`'s steps of `dt = -1/steps` take the noise at time 1 out to the chunk at
        time 0 (denoise_step's velocity v)."""
        steps = steps or self.spec.steps
        cache, _ = self.prefix(prefix_embs, prefix_pad, prefix_att)
        return euler(lambda x, t: self.denoise_step(cache, prefix_pad, x, t), noise, steps)


class VisionReference:
    """The numpy fp32 SmolVLM2 vision stage: the SigLIP tower (`vision_model`) and the
    connector (`pixel_shuffle` then one projection), lerobot's `embed_image`:
    `SmolVLMVisionTransformer(pixel_values, patch_attention_mask)` then `connector`.

    lerobot's policy feeds the images as `pixel_values` alone (the patch attention mask
    `None`): the images arrive resized with padding to `resize_imgs_with_padding` (the
    bicmol config: 256x256 -> 512x512, a square) and normalized to SigLIP's [-1, 1];
    `embed_image` runs the tower on a full patch grid (`patch_attention_mask` None makes
    the tower one of [B, H/patch, W/patch] all-true), then the connector's `pixel_shuffle`
    regroups every `scale` x `scale` patch block into one token of `hidden * scale**2`
    channels and the projection maps it into the text embedding's width.

    Weight names (all float32; `from_hf` composes them the same way `Reference.from_hf`
    does -- the VLM's checkpoint first, the policy's `model.vlm_with_expert.vlm.*` over
    it): `vlm.model.vision_model.embeddings.patch_embedding.{weight,bias}` (the patch
    conv), `...embeddings.position_embedding.weight` (the position table, NaViT-style
    interpolated by the bucketized fractional coordinates), `...encoder.layers.{i}.` the
    `layer_norm1`, `self_attn.{q,k,v,out}_proj`, `mlp.fc1/fc2` and `layer_norm2` weights
    and biases, `...post_layernorm.{weight,bias}` and
    `vlm.model.connector.modality_projection.proj.weight` (a no-bias Linear).
    """

    def __init__(self, spec: VisionSpec, weights: dict[str, np.ndarray]):
        base = "vlm.model.vision_model.encoder.layers."
        assert spec.layers == 1 + max(int(k[len(base):].split(".")[0]) for k in weights
                                      if k.startswith(base)), "the tower's layers are all there"
        self.spec = spec
        self.w = weights
        if spec.act not in ("gelu_pytorch_tanh",):
            raise NotImplementedError(f"the tower's hidden_act: {spec.act}")

    @classmethod
    def from_hf(cls, policy_dir, vlm_dir=None) -> "VisionReference":
        """A lerobot policy directory over its VLM's checkpoint directory (the policy
        config's `vlm_model_name`'s hub cache snapshot by default), the Spec with the
        tower's shapes (the policy's config holds `scale_factor`)."""
        if vlm_dir is None:
            vlm_dir = hf_snapshot(json.loads((Path(policy_dir) / "config.json").read_text())["vlm_model_name"])
        weights = {}
        weights.update({"vlm." + k: x for k, x in
                        read_safetensors(next(Path(vlm_dir).glob("*.safetensors"))).items()})
        for k, x in read_safetensors(next(Path(policy_dir).glob("*.safetensors"))).items():
            if k.startswith("model.vlm_with_expert.vlm.model.vision_model") or \
                    k.startswith("model.vlm_with_expert.vlm.model.connector"):
                weights["vlm." + k[len("model.vlm_with_expert."):]] = x
        return cls(VisionSpec.from_hf(policy_dir, vlm_dir), weights)

    def embeddings(self, pixel_values, patch_attention_mask=None):
        """The patch conv, then the position table's rows at the NaViT bucketized
        fractional coordinates: lerobot's `SmolVLMVisionEmbeddings.forward`. Returns
        (embeds [B, L, hidden], the patch's mask [B, L])."""
        s = self.spec
        b, ch, h, w = pixel_values.shape
        hp, wp = h // s.patch, w // s.patch
        if patch_attention_mask is None:
            patch_attention_mask = np.ones((b, hp, wp), bool)
        patch_attention_mask = np.asarray(patch_attention_mask, bool)
        # the patch conv: kernel (patch, patch), stride (patch, patch), valid padding --
        # the checkpoint's [hidden, ch, patch, patch] weight, read as a matmul over the
        # (ch, kh, kw)-ordered windows
        x = np.asarray(pixel_values, np.float32).reshape(b, ch, hp, s.patch, wp, s.patch)
        x = x.transpose(0, 2, 4, 1, 3, 5).reshape(b, hp * wp, ch * s.patch * s.patch)
        kernel = self.w["vlm.model.vision_model.embeddings.patch_embedding.weight"]
        seg = self.w["vlm.model.vision_model.embeddings.patch_embedding.bias"]
        embs = linear(x, kernel.reshape(s.hidden, ch * s.patch * s.patch), seg)

        # the position ids: the tower's num_patches_per_side buckets of the fractional
        # coordinates (1 / nb of the mask's steps, clamped to 1 - 1e-6), bucketized
        # `right=True`: torch.bucketize == numpy's searchsorted's right side
        n_side = s.image_size // s.patch
        boundaries = np.arange(np.float32(1.0) / n_side, np.float32(1.0),
                               np.float32(1.0) / n_side, dtype=np.float32)
        nb_h = patch_attention_mask[:, :, 0].sum(-1)          # the grid's true rows
        nb_w = patch_attention_mask[:, 0, :].sum(-1)          # and columns
        # the fractional coordinates 0 .. 1 - 1/step at the mask's steps (lerobot's clamp at
        # 1 - 1e-6), the rows' and columns' positions bucketized `right=True`:
        # torch.bucketize == numpy's searchsorted's right side
        frac_h = np.minimum(                                    # [B, max_h]
            np.arange(patch_attention_mask.shape[1], dtype=np.float32)[None]
            * (np.float32(1.0) / np.asarray(nb_h, np.float32))[:, None],
            np.float32(1.0 - 1e-6))
        frac_w = np.minimum(                                    # [B, max_w]
            np.arange(patch_attention_mask.shape[2], dtype=np.float32)[None]
            * (np.float32(1.0) / np.asarray(nb_w, np.float32))[:, None],
            np.float32(1.0 - 1e-6))
        bucket_h = np.searchsorted(boundaries, frac_h, side="right")   # [B, max_h]
        bucket_w = np.searchsorted(boundaries, frac_w, side="right")   # [B, max_w]
        pos_ids = bucket_h[:, :, None] * n_side + bucket_w[:, None, :]
        pos_ids = pos_ids.reshape(b, -1)
        position_ids = np.zeros((b, hp * wp), np.int64)
        flat = patch_attention_mask.reshape(b, -1)
        position_ids[flat] = pos_ids[flat]
        return embs + self.w["vlm.model.vision_model.embeddings.position_embedding.weight"][position_ids], \
            flat

    def tower(self, pixel_values, patch_attention_mask=None):
        """The ViT-S stack: lerobot's
        `SmolVLMVisionTransformer(pixel_values, patch_attention_mask).last_hidden_state`
        up to (and including) its `post_layernorm`. Returns [B, L, hidden]."""
        s = self.spec
        x, flat = self.embeddings(pixel_values, patch_attention_mask)
        b, n = x.shape[0], x.shape[1]
        col_mask = np.broadcast_to(flat[:, None, :], (b, n, n))      # the padded keys out
        for i in range(s.layers):
            n0 = f"vlm.model.vision_model.encoder.layers.{i}"
            h1 = layer_norm(x, self.w[f"{n0}.layer_norm1.weight"], self.w[f"{n0}.layer_norm1.bias"],
                            s.ln_eps)
            q = linear(h1, self.w[f"{n0}.self_attn.q_proj.weight"],
                       self.w[f"{n0}.self_attn.q_proj.bias"]).reshape(b, n, s.heads, s.head)
            k = linear(h1, self.w[f"{n0}.self_attn.k_proj.weight"],
                       self.w[f"{n0}.self_attn.k_proj.bias"]).reshape(b, n, s.heads, s.head)
            v = linear(h1, self.w[f"{n0}.self_attn.v_proj.weight"],
                       self.w[f"{n0}.self_attn.v_proj.bias"]).reshape(b, n, s.heads, s.head)
            o = attend(q, k, v, col_mask, s.head)                   # the tower's own scale
            o = linear(o.reshape(b, n, s.heads * s.head), self.w[f"{n0}.self_attn.out_proj.weight"],
                       self.w[f"{n0}.self_attn.out_proj.bias"])
            x = x + o
            h2 = layer_norm(x, self.w[f"{n0}.layer_norm2.weight"], self.w[f"{n0}.layer_norm2.bias"],
                            s.ln_eps)
            act = gelu_pytorch_tanh(linear(h2, self.w[f"{n0}.mlp.fc1.weight"],
                                           self.w[f"{n0}.mlp.fc1.bias"]))
            x = x + linear(act, self.w[f"{n0}.mlp.fc2.weight"], self.w[f"{n0}.mlp.fc2.bias"])
        return layer_norm(x, self.w["vlm.model.vision_model.post_layernorm.weight"],
                          self.w["vlm.model.vision_model.post_layernorm.bias"], s.ln_eps)

    def connector(self, image_hidden_states):
        """lerobot's `embed_image`'s tail: `SmolVLMConnector`: the pixel_shuffle's regroup
        then the no-bias projection into the text embedding's width. Returns the images'
        text-space embeddings [B, L / scale**2, the text hidden]."""
        s = self.spec
        x = pixel_shuffle(image_hidden_states, s.scale)
        return linear(x, self.w["vlm.model.connector.modality_projection.proj.weight"])

    def forward(self, pixel_values, patch_attention_mask=None):
        """The whole stage: `tower` then `connector`, lerobot's `embed_image`."""
        return self.connector(self.tower(pixel_values, patch_attention_mask))
