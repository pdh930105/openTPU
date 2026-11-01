# SmolVLA on openTPU

SmolVLA is lerobot's vision-language-action policy: a SmolVLM2-500M VLM's SigLIP tower and
text stack as the encoder, a narrower Llama-style expert transformer over the tokens, and a
flow-matching action head that denoises a chunk of future actions in `num_steps` Euler
steps. The VLM's encoder runs once per observation (`embed_prefix`), then the expert runs
after it repeatedly, the flow's `sample_actions`. The card-side goal at this stage is the
same the MiniCPM-V integration started with (`docs/minicpmv.md`): a numpy fp32 reference
whose every piece is checked against the lerobot oracle, then the model mapped onto an
openTPU design on paper -- the registry, the tensor placement plan and the checks -- before
any kernels.

## 1. The checkpoints

The policy lives at `bicmol/smolvla-libero` (HF hub cache, a self-sufficient read: lerobot's
`SmolVLAPolicy` loads it, the config says `type: smolvla`, `vlm_model_name`. The VLM's
finetuned copy rides along inside the policy's own shards, so `model.vlm_with_expert.vlm.*`
keys over the hub's VLM work the same both ways). Its base VLM is
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (`hub/models--HuggingFaceTB--SmolVLM2-500M-*`),
which owns the `vision_config` originals and the connector's grand list -- one tensor, given
no Perceiver Resampler here. The policy's config decides everything else:

```
type=smolvla, vlm_model_name=HuggingFaceTB/SmolVLM2-500M-Video-Instruct
num_vlm_layers=16, num_expert_layers=16, expert_width_multiplier=0.75
chunk_size=50, num_steps=10, max_state_dim=max_action_dim=32, tokenizer_max_length=48
min_period=0.004, max_period=4.0, add_image_special_tokens=false
```

The VLM's own shapes (hidden 960, 15 heads / 5 kv of 64, intermediate 2560) come from its
text config; the expert's width is the multiplier's (720) and its intermediate lerobot's
rounding (2048), its layers 16/16 so `multiple_of` is 1 (an expert layer per VLM layer).

## 2. The numpy fp32 reference (`opentpu/llm/smolvla.py`)

numpy only, no torch: a hand-read safetensors header (`read_safetensors`, bf16 upcast by
`<< 16`), two Specs (`Spec`: the text+expert+flow shapes; `VisionSpec`: the tower's), and
two run right sides (`Reference`, `VisionReference`), each `from_hf`-loaded from the fused
checkpoint with the same rules: the VLM's checkpoint first, the policy's
`model.vlm_with_expert.*` keys over it. The stages:

- **embed_prefix**: the images' tokens and the language tokens' embeddings times
  `sqrt(hidden)` (960) and the state through `state_proj`, one token kind-1 -- lerobot's
  `make_att_2d_masks` over the three parts: the prefix's kinds 0, the suffix's kind 1, and
  sharing the prefix's K/V there like a bidirectional stage.
- **the RoPE, the attention and the flow**: `apply_rope` (=`lerobot`의, 길이 단위
  10000), additive BIG_NEG attention (the eager path), the time embedding's
  `min/max_period` sin/cos pairs, `euler`'s `dt = -1/steps`.
- **denoise/sample**: the expert's 16 layers with every 2nd cross-attending the fixed K/V
  cache the prefix's run filled (`self_attn_every_n=2`, mode `cross_attn`), then the
  wrapper's action_time MLP and `action_out_proj` in the Euler steps.

- **VisionReference**: the tower's NaViT-style embeddings position ids (`bucketize
  right=True` == `np.searchsorted("right")` on clamped fractional coords), the patch
  conv as one matmul over the window's `(c, kh, kw)` rows, 12 pre-norm blocks (LN →
  heads, bias) + `post_layernorm`, then the connector: `pixel_shuffle(scale_factor=4)`
  and one Linear(12288 → 960)` (no bias; no resampler).

One caveat documented in code: the tower's hidden state `gelu_pytorch_tanh` and every CC
shape in `VisionSpec` are what `image_size // patch_size` buckets give (32×32 = 1024
patches; per image 64 tokens after the shuffle) -- the bicmol policy never masks images,
so the masked paths were validated against the transformers tower on a synthetic mask but
the policy never uses them.

## 3. The oracle (`tools/smolvla_hf.py`)

The environment is the project's own, built by `uv sync --extra smolvla` (pyproject.toml's
`smolvla` extra pins the versions this run used -- lerobot 0.6.1, torch 2.11.0, transformers
5.5.4, numpy 2.2.6, Python 3.12; `uv.lock` carries the rest). `HF_HUB_OFFLINE=1
.venv/bin/python tools/smolvla_hf.py` runs lerobot's torch policy beside the numpy fp32
reference at the same inputs. Current run:

```
time_embedding                 rel 0.0        embedding identical
embed_prefix.embs              rel 2.2e-9
prefix cache K/V (16 layers)   rel up to 3.4e-6
denoise_step v_t (x2)          rel 2.5e-7 / 3.0e-7
sample_actions chunk           rel 7.2e-7
euler schedule identity test   rel 1.5e-7
resize_with_pad (4 shapes)     rel 0 / 4.5e-8 (bit for bit a square)
prepare_images ([-1, 1])       rel 6.8e-8
vision tower (512x512)         rel 3.2e-6
vision tower (masked 8x12/32x32) rel 3.4e-6
vision tower (512x256, rect)   rel 3.2e-6
vision connector + embed_image rel 1.5e-6
embed_prefix (2 cameras)       rel 1.3e-6
sample_actions (2 cameras)     rel 5.1e-5   ← the full policy, the images included: ALL PASS
```

(Tolerance 2e-4; both sides fp32 so the drift is matmul order's.)

## 4. The registry (`opentpu/llm/__init__.py`)

`load_spec` reads the config's `model_type`, or a lerobot policy's `type` -- `type:
"smolvla"` -> `smolvla.Spec.from_hf(policy_dir)`; the VLM's checkpoint resolves by
hub cache from the policy config's `vlm_model_name` (`hf_snapshot`).
`MODELS` grew `"smolvla-libero": "hf:bicmol/smolvla-libero"` and
`"smolvlm2-500m": "hf:HuggingFaceTB/SmolVLM2-500M-Video-Instruct"`, and `model_dir` takes
a direct `"hf:org/model"` id next to the `models/` short names -- the VLA checkpoints live
in the HF hub cache, not the repository.

## 5. The card's tensor placement plan (`Spec.placement` / `Placement`)

`Spec.check(cfg, vision)` covers what no padding heals: the expert's query group
(15/5 = 3) against the MXU columns (the card decodes an expert like an LM so the same
gates as the LMs) and every stage's inner K against `ACT_BLOCKS * D`. Everything else,
SmolVLA's 720/960 widths include, is chunk-padding that `Placement` already absorbs:

```
target YPCB-00338 (S 1, D 128, MCOLS 4, ACT 128 blocks, DRAM 4 GiB) → check OK
```

`Placement.from_checkpoint(policy, vlm[, wformat, cfg])` fuses the checkpoints' inventories
(header-only, no weights) into the reference-named threads (`canonical`, `stage_of`), in
five stages -- the naming matches `Reference` / `VisionReference` word for word. One rule
matters before the table: **the fusion truncates the VLM's text stack to the policy's
`num_vlm_layers`**. The hub's SmolVLM2 ships 32 text layers; the bicmol policy uses 16
("its copies are layers 0..15, its own overlay's one is what the reference reads"), so the
plan keeps the used layers only -- the placed total is the model's own 506 tensors, the
hub's dead 16 layers are nobody's business:

| stage | tensors | native MiB | placed (bf16) | pads | pieces@1,712,128B |
|---|---|---|---|---|---|
| tower (`vlm.model.vision_model.*`)    | 197 | 164.9 | 164.9 | 0  | 72  |
| connector (`vlm.model.connector.*`)   | 1   | 22.5  | 22.5  | 0  | 14  |
| text (`vlm.model.text_model.*`, `vlm.lm_head`) | 147 | 480.5 | 507.6 | 98 | 358 |
| expert (`vlm_with_expert.lm_expert.*`)| 145 | 190.5 | 197.3 | 96 | 96  |
| heads (`state/action/time/normalize*`)| 16  | 6.2   | 3.6   | 5  | 2   |
| **total** (the hub's 32 -> the used 16)| 506 | 864.6 | 895.8 | 199 | 542 |

- the pads hug the real story: the expert's `720 -> 768` rows and its cross layers'
  `320 -> 384`, the text's `960 -> 1024` (114 tensors over), the state/K `32 -> 128`,
  the patch conv's `(768, 3, 16, 16)` read as the window's `(768, 768)` matrix
  (`from_hf_shape`).
- every MM's K in every format's chunk of `S*D`; a uniform wformat places the whole
  used model: `bf16 895.8 MiB`, `int8 447.9`, `fp4/int4/nvfp4 224.0` -- all inside this
  design's 4-GiB DRAM with room to spare (the policy emits no token logits, so neither the
  `vlm.lm_head`'s read nor a vocab-KV needs more than its weights).
- the holes a 2-stage plan can move to the expert slots (along rows, `Placement.pieces`):
  156 tensors over the 1,712,128-byte slot cut to 542 pieces. The stage-ordering blocks
  (MiniCPM-V's `MAX_PIECE`) continue to decide resident-vs-staged when the kernels exist.

The plan's `Spec.image` is no longer a stub: `Image` (opentpu/llm/smolvla.py, the kernels
stage's first step) places the fused checkpoint's tensors at byte addresses in the run's
format -- the Placement's order and truncation, every matrix K-padded to whole S * D chunks
and quantized (int8 / int4 / fp4 / nvfp4, `Q.quantize_mxu`), the norms and biases fp32
verbatim -- then the policy's areas: the text stack's K/V cache (`cap` tokens, V^T untiled
-- `VitKV`: the prefix kernel appends a mask group's rows at a loop-dependent token), the
tower's crop work areas and its KV scratch, the connector's rows, the prefix's rows (the
projections' K: hidden padded to whole chunks, 960 -> 1024, the pad columns zero), its RoPE
rows and the additive mask tiles (the host's), the expert's suffix and cross mask tiles and
suffix RoPE rows (the host's), the chunk's rows (padded to the expert's K, 720 -> 768),
the time embedding and the flow's x and actions (padded to 32 -> 128), and the prefix's
K/V in fp32 for the expert's 8 cross layers (`xk`/`xv`, the re-projection's operands).

On the real checkpoint: 506 tensors (the plan's), weights 453.9 MiB with the scales (the
plan's 447.9 estimate), 495.5 MiB of the card's 4 GiB at cap 512 (the text stack's caches
10.3). `load_weights` composes the fused dict
(`Reference.from_hf`'s rules, the policy's copies over the hub's); the fusion strips the
whole `model.vlm_with_expert.vlm.` prefix (the policy's overlays used to land at
`vlm.vlm.*`, harmless while the oracle passed -- the checkpoint's VLM copies are the hub's
-- and the oracle still passes with the overlays winning). The kernels' views are
`descriptors()`: `q`/`t` per name, `text_layer(li)` / `expert_layer(e)` (the cross layers'
re-projections as `cross_kv`), the I/O areas as Tensors.

## 6. The tools and tests

- the environment: `uv sync --extra smolvla` builds `.venv` -- Python 3.12 with lerobot
  0.6.1, torch 2.11.0, transformers 5.5.4, numpy 2.2.6 and pytest 9.2.0, the versions the
  oracle's ALL PASS ran with (pinned in pyproject.toml's `smolvla` extra, locked in
  `uv.lock`; lerobot 0.6.1 needs Python >= 3.12, hence the extra's marker). `.venv/bin/python`
  runs the oracle, the plan and the tests.
- `tools/smolvla_plan.py` — the placement's report against any target design (the
  stages' tables, the fit per uniform format, the padded widths with `--pads`).
- `tools/smolvla_card.py` — the card side at the real checkpoint's sizes: the whole
  pipeline on the ISA simulator (the tower a camera, the prefix's caches read back, the
  flow's chunk) against the fp32 reference, and the lerobot oracle beside it
  (`--no-hf` skips it). ~30 min, dominated by the tower's 1024-patch crops.
- `tests/test_smolvla_plan.py` (+test_smolvla.py's 14) — 9 tests around a handmade policy
  over a handmade VLM: `load_spec`'s policy branch, `model_dir`'s `hf:` ids, canonical
  name/stage rules, the fused inventory equal to the kept headers' bytes (the truncation
  applied), the hub's layers beyond `num_vlm_layers` dropped, chunk padding and whole-row
  piece cutting over the slot bytes, `Spec.check` pass/fail messages, the DRAM fit under
  bf16/int8/fp4, and `from_hf_shape`'s conv flattening.
- `tests/test_smolvla_image.py` — 5: the Image's placement (the stage order, the K padding,
  the truncation), `build`'s round trip (a matrix's bytes are the quantizer's over its
  padded rows), `descriptors` (the text and expert layers, the cross layers' `cross_kv`),
  the formats and the one-slice rule, and `load_weights` equal to `Reference.from_hf`'s
  dict.
- `tests/test_smolvla_tower.py` — 4: the tiny tower and connector on the ISA simulator vs
  `VisionReference` (cosine >= 0.999 a row), `host_rows`' padding and position ids, and
  the real-sized tower's 38 programs tracing for the card.
- `tests/test_smolvla_text.py` — 2: the tiny text stack's prefix run on the ISA simulator,
  every layer's K/V cache read back and compared with `Reference.prefix`'s (cosine >= 0.999
  a row, the padded rows excepted and unread: their query's keys are all masked), and the
  real-sized stack's 32 programs tracing for the card (a 177-row prefix).
- `tests/test_smolvla_expert.py` — 3: one denoise step's v_t (cosine >= 0.999 a row) and the
  full 8-step chunk (cosine >= 0.999) against `Reference.denoise_step` / `sample_actions` on
  the ISA simulator, and the real-sized expert's 18 programs plus its 8 cross layers tracing
  for the card (a 50-row chunk).
- `tests/test_smolvla_policy.py` — 4: `Policy.actions` -- one observation (a uint8 non-square
  crop and a square fp32 camera, the host's resize_with_pad and [-1, 1]) through the whole
  card pipeline (tower, connector, prefix, text stack, expert, the 8 Euler steps) vs
  `Reference.sample_actions` (cosine >= 0.999 a row), the preprocessing's conventions (the
  left/top padding, the uint8 scale), and `PolicyEngine`: lerobot's action queue
  (`n_action_steps` of a chunk's head an observation, the chunk re-run when the queue
  empties, the cross layers' re-projection once a prefix -- the runs counted), and the
  board's way (a start+wait backend: every program started, the actions the simulator's,
  bit for bit).
- the oracle's ALL PASS above.

## 7. What remains from here

The kernels stage, biggest to smallest. **Done: the tower and the connector** (`Vision` in
opentpu/llm/smolvla.py: kernels/vit.py's phases -- embed, qkv, attend, out_mlp with the
tower's LN biases folded into the linears' -- plus `vit_project`, the connector's one MM,
its K 12288 in `stationary`/`quantize_into` parts; `Vision.encode` runs them on a backend,
the pixel_shuffle's regroup and the NaViT position rows on the host; tests/test_smolvla_tower.py:
a tiny tower's rows vs `VisionReference` at cosine >= 0.999, the real-sized 12-layer
programs' fit). **Done: the host's prefix composition** (`Prefix.compose`: the cameras'
rows sqrt(hidden)-scaled, the language rows gathered and scaled, the state's row, their
pads/kinds/positions, the RoPE rows at lerobot's wavelength 10000, and the additive mask
tiles -- kernels/attention.py's `Additive`, -0/-inf, the query groups of MCOLS rows x the
key blocks of ATTN_BLOCK; `Prefix` writes the Image's prefix/rope/mask areas, tests/
test_smolvla_prefix.py checks it equal to `Reference.embed_prefix` and
`make_att_2d_masks` bit for bit). **Done: the text stack's prefix run** (`TextStack`:
`prefix_kv` and `prefix_layer` traced for each of the 16 layers, tests/
test_smolvla_text.py). Its shape follows the prefix's bidirectional attention, which a
causal rows-run cannot be: a layer's K/V pass appends every row's K (RoPE'd at the host's
rows) and V to the layer's cache before any of its rows attends, and only then the layer's
run -- q, the attention over the whole cache with the prefix-LM additive tiles, o_proj and
the SwiGLU MLP -- reads and rewrites the residual rows. Both are hardware loops over mask
groups of MCOLS rows (`row_groups`): a group is exactly one tile of the mask table
(`Additive`, `blocks` per key block), so a group's K/V appends at a loop-dependent token
(hence the untiled V^T) and its rows are its own in the prefix area -- no other work area,
which keeps the activation width at the projections' K (960 -> 1024, the pad columns zero;
the QACT needs whole D blocks, and the RMSNorm's scale is over the 960 real columns). One
program per layer a pass (32 a prefix), the 177-row bicmol prefix tracing for the card.
**Done: the expert's denoising and the flow's Euler loop** (`Expert`: `suffix_embed`,
`expert_self` / `expert_cross`, `cross_prep`, `expert_head`; tests/test_smolvla_expert.py).
The chunk's rows live in their own area between the layers, padded to the expert's K
(720 -> 768; the actions' 32 -> 128): `embed_suffix` is the action_in_proj, the step's time
row beside it and the action_time MLP (their biases too), the layers alternate as the
checkpoint says -- a self layer appends the chunk's own K/V after the prefix's rows in the
VLM layer's cache and attends both (the suffix mask: the prefix's pads and the chunk's
causal rows), a cross layer attends the prefix's cache alone, its q RoPE'd at the
reference's re-zeroed positions (0 .. chunk-1) -- and the readout is the last norm,
action_out_proj and the Euler update `x_t += dt * v_t`. The cross layers' K/V are
`linear(prefix K/V, k/v_proj)`, step invariant: `prepare` re-projects them once a prefix.
The prefix's K/V pass also writes those rows in fp32 (`xk`/`xv`): the card's cache is int8
and cannot be an MM operand, and the fp32 rows are what the reference re-projects anyway.
The 10 Euler steps are the same 18 programs (the suffix's embedding, 16 layers, the
readout), the host writing each step's time row (the card has no sin/cos) and the card
taking x_t from step to step; the tiny chunk is the reference's at cosine >= 0.999.
**Done: the host's preprocessing and the policy driver** (`resize_with_pad` -- lerobot's
left/top-padded bilinear, the oracle checks it bit for bit -- `prepare_images`' [-1, 1]
scale, and `Policy`: one observation in, a chunk out, the three stages' runs in order and
the cross layers' re-projection once a prefix length; tests/test_smolvla_policy.py: the
whole tiny pipeline vs `Reference.sample_actions` at cosine >= 0.999, the oracle's own
preprocessing checks). The language tokens, their pads and the state are the lerobot
processor pipeline's (tokenizer, the state's normalization) -- what the model's math reads.
**Done: the engine integration** (`PolicyEngine`: the image, the backend and the policy's
drivers, lerobot's action queue -- `n_action_steps` of a chunk's head an observation, the
chunk re-run when the queue empties, the cross layers' re-projection once a prefix length,
the runs' counters and the wall time collected; the runs backend-agnostic -- `_run` takes
the ISA simulator's `run(args)` or the board's `start` + `wait`, so the same programs run
the card's way, bit for bit). The real checkpoint's card side is `tools/smolvla_card.py`
(the whole pipeline at the deployment's sizes on the ISA simulator, each stage against the
fp32 reference and the lerobot oracle beside it; the tiny handmade model stays what the
unit tests check, as the other models' `tools/validate.py` chain). What a card session
needs beyond the simulator: the board backend's image load and program area.

Next: that board run. π0.5 (PaliGemma + Gemma
expert) and GR00T N1.6 (Cosmos + AdaLN DiT) follow the same order -- reference, oracle,
registry, placement, kernels -- on the card sessions.
