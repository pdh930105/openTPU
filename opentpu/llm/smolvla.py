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

import numpy as np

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

    def image(self, *a, **kw):
        """Not yet: the kernels stage turns this placement into the DRAM image's byte
        addresses, formats per tensor kind and the piece tables (MiniCPM-V's
        `Spec.image`, docs/minicpmv.md 4). Until then a plan run is the card's truth."""
        raise NotImplementedError("SmolVLA's card image comes with the kernels stage; "
                                  "see Placement (opentpu/llm/smolvla.py)")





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
        policy_dir, vlm_dir = Path(policy_dir), vlm_dir and Path(vlm_dir) or (
            hf_snapshot(json.loads((Path(policy_dir) / "config.json").read_text())["vlm_model_name"]))
        spec = Spec.from_hf(policy_dir, vlm_dir)
        weights = {}
        weights.update({"vlm." + k: x
                        for k, x in read_safetensors(next(vlm_dir.glob("*.safetensors"))).items()})
        for k, x in read_safetensors(next(policy_dir.glob("*.safetensors"))).items():
            if k.startswith("model.vlm_with_expert.vlm."):
                weights["vlm." + k[len("model.vlm_with_expert."):]] = x   # the policy's copy over it
            elif k.startswith("model."):
                weights[k[len("model."):]] = x
        return cls(spec, weights)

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
