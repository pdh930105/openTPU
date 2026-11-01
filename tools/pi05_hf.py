"""The lerobot oracle for `opentpu/llm/pi05.py`'s numpy reference.

Runs lerobot's real π0.5 (torch, the `lerobot/pi05_libero_finetuned_v044` checkpoint this
machine already caches) beside the numpy reference at the exact same inputs, all float32:
the time embedding's sinusoidal table; the prefix's composition (PaliGemma's language
rows under their right padding and the image slots); the prefix's post-RoPE K/V cache per
layer; one denoising step's velocity (the expert's adaRMS gates and the attention over
the PaliGemma cache); and the flow's Euler steps. The vision stage gets its own (the
SigLIP tower, the learned position table and the biased projector), and the host's
preprocessing too (`resize_with_pad_centered` against openpi's centered
`resize_with_pad_torch`, and `prepare_images`' [-1, 1] scale). Reports the relative error
of every stage and fails the run on one above tolerance.

    uv sync --extra smolvla
    HF_HUB_OFFLINE=1 .venv/bin/python tools/pi05_hf.py [--steps 10] [--batch 1]
        [--policy DIR] [--skip-end-to-end]
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opentpu.llm.pi05 import (Reference, Spec, VisionReference, VisionSpec,  # noqa: E402
                              euler, prepare_images, resize_with_pad_centered,
                              time_embedding)

HUB = Path.home() / ".cache" / "huggingface" / "hub"
POLICY_DIR = sorted(glob.glob(str(
    HUB / "models--lerobot--pi05_libero_finetuned_v044/snapshots/*")))[-1]

SEED = 42
TOL = 5e-4          # both sides run fp32; the matmul's order is the only source of drift,
                    # and π0.5's 18 layers of 16384-wide MLPs accumulate more of it than
                    # SmolVLA's 16 of 2560 (2e-4 there); a real bug -- a mask, a RoPE, an
                    # adaRMS gate -- lands at 1e-1, not a few 1e-4
IMG_TOL = 1e-4      # the host's bilinear: fp32 torch against numpy's fp64 arithmetic


def rel(a, b):
    """The relative L2 error of a numpy against the oracle's torch tensor."""
    a = np.asarray(a, np.float64)
    b = b.double().numpy() if torch.is_tensor(b) else np.asarray(b, np.float64)
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)


def check(name, x, oracle, tol=TOL):
    r = rel(x, oracle)
    ok = r < tol
    print(f"{'PASS' if ok else 'FAIL'}  {name:44s} rel = {r:.3e}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=POLICY_DIR)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--steps", type=int, default=None,
                    help="the flow's Euler steps (default: the checkpoint's 10)")
    ap.add_argument("--skip-end-to-end", action="store_true")
    ap.add_argument("--double", action="store_true",
                    help="the oracle in float64 (the numpy side's own precision: the drift"
                         " is then the reference's, ~1e-6, instead of fp32's matmul order)")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    from lerobot.configs.policies import PreTrainedConfig          # noqa: E402
    from lerobot.policies.common.vla_utils import (                # noqa: E402
        clone_past_key_values, create_sinusoidal_pos_embedding,
        make_att_2d_masks, prepare_attention_masks_4d)
    from lerobot.policies.pi05 import PI05Policy                    # noqa: E402

    DT = torch.float64 if args.double else torch.float32

    def ft(x):
        """The oracle's tensor of a numpy input, in the run's float."""
        return torch.as_tensor(x, dtype=DT)

    rng = np.random.default_rng(SEED)
    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.device = "cpu"                     # the checkpoint's config asks for cuda
    cfg.compile_model = False              # (autotune chatter, and nothing to compile here)
    policy = PI05Policy.from_pretrained(args.policy, config=cfg)
    # the weights run bf16 in lerobot; both sides run the same float (fp32, or with
    # --double the numpy reference's own precision, which leaves the reference's ~1e-6)
    policy.double() if args.double else policy.float()
    policy.eval()                          # (gradient checkpointing off: use_cache must work)

    # the checkpoint was trained in bf16, so lerobot builds the RoPE table in bf16 and
    # `.float()` only widens the already-rounded values (inv_freq's low mantissa bits are
    # zero: relative errors to 2e-3, an angle error the numpy side's exact fp32 table does
    # not have). Pin the oracle's table to the exact float32 frequencies.
    n_fixed = 0
    for mod in policy.modules():
        if type(mod).__name__ == "GemmaRotaryEmbedding":
            head = mod.inv_freq.shape[0] * 2
            theta = float(mod.config.rope_parameters.get("rope_theta", 10_000.0))
            exact = 1.0 / (theta ** (np.arange(0, head, 2, dtype=np.float64) / head))
            mod.inv_freq = torch.tensor(exact, dtype=torch.float32)
            mod.original_inv_freq = mod.inv_freq.clone()
            n_fixed += 1
    print(f"\nRoPE tables pinned to exact float32 frequencies: {n_fixed}")

    spec = Spec.from_hf(args.policy)
    ref = Reference.from_hf(args.policy)
    steps = args.steps or spec.steps
    B = args.batch
    print(f"\npolicy {args.policy}")
    print(f"spec: hidden {spec.hidden}, expert {spec.expert_hidden}, layers {spec.layers}"
          f", chunk {spec.chunk}, steps {steps}, prefix {spec.prefix_len}"
          f", group {spec.group}")
    oracle = policy.model
    assert spec.hidden == oracle.paligemma_with_expert.paligemma.config.text_config.hidden_size
    assert spec.layers == len(oracle.paligemma_with_expert.paligemma.model.language_model.layers)

    # -- the time embedding ----------------------------------------------------
    t = torch.tensor([0.0, 0.25, 0.5, 1.0], dtype=DT)
    ok = check("time_embedding",
               time_embedding(np.float64(t.numpy()), spec.expert_hidden,
                              spec.min_period, spec.max_period)[:, 0],
               create_sinusoidal_pos_embedding(t, spec.expert_hidden, spec.min_period,
                                                spec.max_period,
                                                device=torch.device("cpu")).to(DT))

    # -- the inputs: a prompt padded on the right, its last rows masked --------
    lang_len = spec.lang_len
    ids, mask = np.zeros((B, lang_len), np.int64), np.ones((B, lang_len), bool)
    for b in range(B):
        n = lang_len - 30 * (b + 1)                     # the real prompt's length
        ids[b, :n] = rng.integers(3, 257000, n)
        mask[b, n:] = False
        ids[b, n:] = 0

    # -- the vision stage: the SigLIP tower and the projector ------------------
    vspec = VisionSpec.from_hf()
    vref = VisionReference.from_hf(args.policy)
    paligemma = oracle.paligemma_with_expert.paligemma
    assert vspec.tokens == spec.image_tokens
    pv = ft(rng.uniform(-1.0, 1.0, (B, 3, vspec.image_size, vspec.image_size)))
    ok &= check("vision tower", vref.tower(pv.numpy()),
                paligemma.model.vision_tower(pixel_values=pv).last_hidden_state)
    n_img = vref.forward(pv.numpy())
    ok &= check("vision stage (embed_image)", n_img,
                oracle.paligemma_with_expert.embed_image(pv))

    # -- the prefix's composition (the tower's output as the image slots) ------
    img_masks = np.ones((B, spec.images), bool)         # (every slot present)
    saved_embed = oracle.paligemma_with_expert.embed_image
    oracle.paligemma_with_expert.embed_image = \
        lambda im, _e=ft(n_img): _e.to(im.dtype)
    embs, pads = ref.embed_prefix(ids, mask, [n_img] * spec.images,
                                  [img_masks[:, i] for i in range(spec.images)])
    o_embs, o_pads, o_att = oracle.embed_prefix(
        [pv] * spec.images, [torch.as_tensor(img_masks[:, i]) for i in range(spec.images)],
        torch.as_tensor(ids), torch.as_tensor(mask))
    oracle.paligemma_with_expert.embed_image = saved_embed
    ok &= check("embed_prefix.embs", embs, o_embs)
    ok_pad = np.array_equal(pads, o_pads.numpy())
    ok &= ok_pad
    print(f"{'PASS' if ok_pad else 'FAIL'}  {'embed_prefix.pad':44s}")
    assert embs.shape == o_embs.shape, (embs.shape, o_embs.shape)

    # -- the prefix's forward: the post-RoPE K/V per layer ---------------------
    att_2d = make_att_2d_masks(torch.as_tensor(pads), torch.zeros(B, embs.shape[1],
                                                                  dtype=torch.int64))
    position_ids = torch.cumsum(torch.as_tensor(pads), dim=1) - 1
    pre_out, cache = oracle.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(att_2d), position_ids=position_ids,
        past_key_values=None, inputs_embeds=[o_embs, None], use_cache=True)
    n_cache, n_pos, n_out = ref.prefix(embs, pads)
    ok &= np.array_equal(n_pos, position_ids.numpy())
    ok &= check("prefix final norm", n_out, pre_out[0])
    for i, layer in enumerate(cache.layers):
        ok &= check(f"prefix cache layer {i:2d} K", n_cache[i][0],
                    layer.keys.transpose(1, 2))
        ok &= check(f"prefix cache layer {i:2d} V", n_cache[i][1],
                    layer.values.transpose(1, 2))

    # -- the suffix: one denoising step's velocity -----------------------------
    x_t = ft(rng.normal(size=(B, spec.chunk, spec.action_dim)))
    timestep = torch.full((B,), 0.5, dtype=DT)
    v_oracle = oracle.denoise_step(prefix_pad_masks=o_pads,
                                   past_key_values=clone_past_key_values(cache),
                                   x_t=x_t, timestep=timestep)
    ok &= check("denoise_step v_t", ref.denoise_step(n_cache, pads, x_t.numpy(),
                                                     timestep.numpy()), v_oracle)

    # the schedule's own times, the caches fresh each step
    for k in sorted({0, steps // 2, steps - 1}):
        tk = torch.full((B,), 1.0 + k * (-1.0 / steps), dtype=DT)
        ok &= check(f"denoise_step v_t (step {k})",
                    ref.denoise_step(n_cache, pads, x_t.numpy(), tk.numpy()),
                    oracle.denoise_step(prefix_pad_masks=o_pads,
                                        past_key_values=clone_past_key_values(cache),
                                        x_t=x_t, timestep=tk))

    # -- the whole flow: the Euler steps over the cached prefix ----------------
    noise = rng.normal(size=(B, spec.chunk, spec.action_dim)).astype(np.float32)
    actions_numpy = ref.sample_actions(ids, mask,
                                       [n_img] * spec.images,
                                       [img_masks[:, i] for i in range(spec.images)],
                                       noise, steps)
    def denoise(x, tt):
        return oracle.denoise_step(prefix_pad_masks=o_pads,
                                   past_key_values=clone_past_key_values(cache),
                                   x_t=ft(x),
                                   timestep=ft(tt).reshape(-1)).numpy()
    actions_oracle = euler(denoise, noise, steps)
    ok &= check(f"sample_actions chunk ({steps} steps)", actions_numpy, actions_oracle)

    # the euler schedule itself: a constant field integrates to noise + steps*dt*v
    x = rng.normal(size=(B, spec.chunk, spec.action_dim)).astype(np.float32)
    field = rng.normal(size=x.shape).astype(np.float32)
    ok &= check("euler(x, constant field)", euler(lambda a, b: field, x, steps),
                x + np.float32(-1.0) * field)

    # -- the host's preprocessing (centered padding, the [-1, 1] scale) --------
    from lerobot.policies.common.vla_utils import resize_with_pad_torch   # noqa: E402
    for h, w in ((256, 256), (224, 224), (300, 400), (480, 640), (640, 480)):
        px = rng.uniform(0.0, 1.0, (B, 3, h, w)).astype(np.float32)
        t = resize_with_pad_torch(ft(px), 224, 224).numpy()
        n = np.stack([resize_with_pad_centered(px[i], 224, 224) for i in range(B)])
        ok &= check(f"resize_with_pad_centered ({h}x{w})", n, t, IMG_TOL)
    px = rng.uniform(0.0, 1.0, (B, 3, 256, 256)).astype(np.float32)
    ok &= check("prepare_images",
                np.stack(prepare_images(list(px), (224, 224))),
                resize_with_pad_torch(ft(px), 224, 224).numpy() * 2 - 1,
                IMG_TOL)

    # -- the whole policy from pixels (three camera slots) --------------------
    if not args.skip_end_to_end:
        pixels = [pv] * spec.images                      # (one tower for all slots)
        masks = [torch.ones(B, dtype=torch.bool) for _ in range(spec.images)]
        actions_numpy_e2e = ref.sample_actions(
            ids, mask, [n_img] * spec.images, [m.numpy() for m in masks], noise, steps)
        actions_oracle_e2e = oracle.sample_actions(
            pixels, masks, torch.as_tensor(ids), torch.as_tensor(mask),
            noise=ft(noise), num_steps=steps)
        ok &= check("sample_actions (end to end)", actions_numpy_e2e, actions_oracle_e2e)

    print(f"\n{'ALL PASS' if ok else 'SOME FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
