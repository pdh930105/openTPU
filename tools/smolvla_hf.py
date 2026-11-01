"""The lerobot oracle for `opentpu/llm/smolvla.py`'s numpy reference.

Runs lerobot's real SmolVLA (torch, the `bicmol/smolvla-libero` checkpoint this machine
already caches) beside the numpy reference at the exact same inputs, all float32:
the prefix's embeddings, shapes and pads; the prefix's post-RoPE K/V cache per layer;
one denoising step's velocity (self and cross layers both); and a whole `sample_actions`
through the flow's ten Euler steps. The vision stage gets its own: the SigLIP tower
(full, masked and non-square grids), the connector and `embed_image`, then the whole
policy again with two cameras. The host's preprocessing too: `resize_with_pad` (a
crop, a square, a wide and a tall one) and `prepare_images`' [-1, 1] scale against
lerobot's torch. Reports the relative error of every stage and fails
the run on one above tolerance.

    uv sync --extra smolvla
    HF_HUB_OFFLINE=1 .venv/bin/python tools/smolvla_hf.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opentpu.llm.smolvla import (Reference, Spec, VisionReference, VisionSpec,  # noqa: E402
                                 euler, prepare_images, resize_with_pad, time_embedding)

HUB = Path.home() / ".cache" / "huggingface" / "hub"
# the newest snapshot of each; the model_id the checkpoint names and the paired VLM
POLICY_DIR = sorted(glob.glob(str(HUB / "models--bicmol--smolvla-libero/snapshots/*")))[-1]
VLM_DIR = sorted(glob.glob(str(
    HUB / "models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/*")))[-1]

B, SEED = 2, 42
TOL = 2e-4          # both sides run fp32; the matmul's order is the only source of drift


def rel(a, b):
    """The relative L2 error of a numpy against the oracle's torch tensor."""
    a = np.asarray(a, np.float64)
    b = b.double().numpy() if torch.is_tensor(b) else np.asarray(b, np.float64)
    n = np.linalg.norm(b)
    d = np.linalg.norm(a - b)
    return d / max(n, 1e-30)


def check(name, x, oracle, tol=TOL):
    r = rel(x, oracle)
    ok = r < tol
    print(f"{'PASS' if ok else 'FAIL'}  {name:38s} rel = {r:.3e}")
    return ok


def main() -> int:
    torch.set_grad_enabled(False)
    from lerobot.policies.common.vla_utils import (          # noqa: E402
        clone_past_key_values, create_sinusoidal_pos_embedding, make_att_2d_masks)
    from lerobot.policies.smolvla import SmolVLAPolicy       # noqa: E402

    rng = np.random.default_rng(SEED)
    policy = SmolVLAPolicy.from_pretrained(POLICY_DIR)
    policy.to("cpu")                         # the checkpoint's config asks for cuda; fp32 cpu
    policy.model.float()                     # the weights run bf16 in lerobot; both sides fp32

    spec = Spec.from_hf(POLICY_DIR, VLM_DIR)
    ref = Reference.from_hf(POLICY_DIR, VLM_DIR)
    print(f"\npolicy {POLICY_DIR}\nvlm    {VLM_DIR}")
    print(f"spec: hidden {spec.hidden}, expert {spec.expert_hidden}, layers {spec.layers}"
          f", chunk {spec.chunk}, steps {spec.steps}, mode {spec.attention_mode}")
    oracle = policy.model
    assert spec.hidden == oracle.vlm_with_expert.vlm.config.text_config.hidden_size
    assert spec.expert_hidden == oracle.vlm_with_expert.expert_hidden_size
    assert spec.layers == oracle.vlm_with_expert.num_vlm_layers

    # the inputs: language tokens + state (the images come later: the vision stage's own math)
    lang_tokens = torch.as_tensor(rng.integers(0, 49280, (B, spec.lang_len)), dtype=torch.long)
    lang_masks = torch.ones(B, spec.lang_len, dtype=torch.bool)
    state = torch.as_tensor(rng.normal(size=(B, spec.state_dim)), dtype=torch.float32)

    # -- the time embedding --------------------------------------------------
    t = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
    ok = check("time_embedding", time_embedding(np.float64(t.numpy()), spec.expert_hidden,
              spec.min_period, spec.max_period)[:, 0],
               create_sinusoidal_pos_embedding(t, spec.expert_hidden, spec.min_period,
                                               spec.max_period, device=torch.device("cpu")).float())

    # -- the prefix's embeddings (language + state, the images' later) --------
    embs, pads, att = ref.embed_prefix(lang_tokens.numpy(), lang_masks.numpy(), state.numpy())
    o_embs, o_pads, o_att = oracle.embed_prefix([], [], lang_tokens, lang_masks, state=state)
    ok &= check("embed_prefix.embs", embs, o_embs)
    # the reference shares the prefix's pad and att across the batch; lerobot expands them
    ok &= np.array_equal(pads, o_pads.numpy())
    ok &= np.array_equal(np.broadcast_to(att, o_att.shape), o_att.numpy().astype(att.dtype))
    print(f"{'PASS' if ok else 'FAIL'}  {'embed_prefix.pad/att':38s}")
    assert embs.shape == o_embs.shape

    # -- the prefix's forward: the cache's post-RoPE K/V per layer -----------
    att_2d = make_att_2d_masks(o_pads, o_att)
    position_ids = torch.cumsum(o_pads, dim=1) - 1
    _, cache = oracle.vlm_with_expert.forward(
        attention_mask=att_2d, position_ids=position_ids, past_key_values=None,
        inputs_embeds=[o_embs, None], use_cache=oracle.config.use_cache)
    n_cache, n_pos = ref.prefix(embs, pads, att)
    for i, layer in enumerate(cache.layers):
        oracle_k, oracle_v = layer.keys, layer.values
        ok &= check(f"prefix cache layer {i:2d} K", n_cache[i][0], oracle_k.transpose(1, 2))
        ok &= check(f"prefix cache layer {i:2d} V", n_cache[i][1], oracle_v.transpose(1, 2))
    assert np.array_equal(n_pos, position_ids.numpy()), "the position ids"

    # -- one denoising step's velocity (the self and cross layers both) -----
    x_t = torch.as_tensor(rng.normal(size=(B, spec.chunk, spec.action_dim)), dtype=torch.float32)
    timestep = torch.full((B,), 0.5, dtype=torch.float32)
    v_oracle = oracle.denoise_step(prefix_pad_masks=o_pads,
                                   past_key_values=clone_past_key_values(cache),
                                   x_t=x_t, timestep=timestep)
    v_numpy = ref.denoise_step(n_cache, pads, x_t.numpy(), timestep.numpy())
    ok &= check("denoise_step v_t", v_numpy, v_oracle)

    # and a second step at the schedule's own time, the caches again fresh
    timestep2 = torch.full((B,), 1.0 + 3 * (-1.0 / spec.steps))
    v_oracle2 = oracle.denoise_step(prefix_pad_masks=o_pads,
                                    past_key_values=clone_past_key_values(cache),
                                    x_t=x_t, timestep=timestep2)
    ok &= check("denoise_step v_t (2nd)", ref.denoise_step(n_cache, pads, x_t.numpy(),
               timestep2.numpy()), v_oracle2)

    # -- a whole sample_actions: the flow's ten Euler steps ------------------
    noise = torch.as_tensor(rng.normal(size=(B, spec.chunk, spec.action_dim)), dtype=torch.float32)
    actions_oracle = oracle.sample_actions([], [], lang_tokens, lang_masks, state, noise=noise)
    actions_numpy = ref.sample_actions(embs, pads, att, noise.numpy())
    ok &= check("sample_actions chunk", actions_numpy, actions_oracle)

    # the euler schedule itself: a field's identity integrand (t must not appear)
    x = rng.normal(size=(B, spec.chunk, spec.action_dim)).astype(np.float32)
    target = rng.normal(size=x.shape).astype(np.float32)
    ok &= check("euler(x, noise->field)", euler(lambda a, b: x - target, x, spec.steps), target)

    # -- the vision stage: the SigLIP tower and connector ---------------------
    vspec = VisionSpec.from_hf(POLICY_DIR, VLM_DIR)
    vref = VisionReference.from_hf(POLICY_DIR, VLM_DIR)
    vlm_model = oracle.vlm_with_expert.get_vlm_model()
    tower, connector = vlm_model.vision_model, vlm_model.connector

    # -- the host's preprocessing (resize_with_pad, the [-1, 1] scale) ---------
    from lerobot.policies.common.vla_utils import resize_with_pad as torch_rwp
    for h, w in ((300, 400), (512, 512), (240, 640), (512, 256)):
        x = rng.uniform(0.0, 1.0, (B, 3, h, w)).astype(np.float32)
        t = torch_rwp(torch.as_tensor(x), 512, 512, pad_value=0.0).numpy()
        n = np.stack([resize_with_pad(x[i], 512, 512) for i in range(B)])
        ok &= check(f"resize_with_pad ({h}x{w})", n, t, 1e-6)
    pv0 = rng.uniform(0.0, 1.0, (B, 3, 300, 400)).astype(np.float32)
    ok &= check("prepare_images", np.stack(prepare_images(list(pv0), (512, 512))),
                torch_rwp(torch.as_tensor(pv0), 512, 512, pad_value=0.0).numpy() * 2 - 1,
                1e-6)

    # the policy's own inputs: pixel_values resized+padded to 512x512 (a square), [-1, 1]
    pv = torch.as_tensor(rng.uniform(-1.0, 1.0, (B, 3, 512, 512)), dtype=torch.float32)
    ok &= check("vision tower (512x512)", vref.tower(pv.numpy()),
                tower(pixel_values=pv, patch_attention_mask=None).last_hidden_state)
    ok &= check("vision connector", vref.forward(pv.numpy()),
                connector(tower(pixel_values=pv, patch_attention_mask=None).last_hidden_state))
    # the policy's embed_image is just the two, run back to back
    ok &= check("embed_image", vref.forward(pv.numpy()), oracle.vlm_with_expert.embed_image(pv))

    # a masked grid: 8 of the 32 rows' first 12 columns -- the blocks and buckets rescale
    mask = np.zeros((B, 32, 32), bool)
    mask[:, :8, :12] = True
    mask_t = torch.as_tensor(mask)
    ok &= check("vision tower (masked)", vref.tower(pv.numpy(), mask),
                tower(pixel_values=pv, patch_attention_mask=mask_t).last_hidden_state)

    # a non-square image: 512x256 (a 32x16 grid, no padding), the connector's own path
    # needs a square so the tower alone
    pv_r = torch.as_tensor(rng.uniform(-1.0, 1.0, (B, 3, 512, 256)), dtype=torch.float32)
    ok &= check("vision tower (512x256)", vref.tower(pv_r.numpy()),
                tower(pixel_values=pv_r, patch_attention_mask=None).last_hidden_state)

    # -- the whole policy with 2 cameras: embed_prefix's picture rows then the flow ----
    images = [torch.as_tensor(rng.uniform(-1.0, 1.0, (B, 3, 512, 512)), dtype=torch.float32)
              for _ in range(2)]
    img_masks = [torch.ones(B, dtype=torch.bool) for _ in range(2)]
    embs_i, pads_i, att_i = ref.embed_prefix(
        lang_tokens.numpy(), lang_masks.numpy(), state.numpy(),
        images=[vref.forward(im.numpy()) for im in images])
    o_embs_i, o_pads_i, o_att_i = oracle.embed_prefix(images, img_masks, lang_tokens, lang_masks,
                                                      state=state)
    ok &= check("embed_prefix (2 cameras).embs", embs_i, o_embs_i)
    assert embs_i.shape == o_embs_i.shape
    ok &= np.array_equal(pads_i, o_pads_i.numpy())
    ok &= np.array_equal(np.broadcast_to(att_i, o_att_i.shape),
                         o_att_i.numpy().astype(att_i.dtype))
    print(f"{'PASS' if ok else 'FAIL'}  {'embed_prefix (2 cameras).pad/att':38s}")

    noise_i = torch.as_tensor(rng.normal(size=(B, spec.chunk, spec.action_dim)), dtype=torch.float32)
    actions_oracle_i = oracle.sample_actions(images, img_masks, lang_tokens, lang_masks, state,
                                             noise=noise_i)
    actions_numpy_i = ref.sample_actions(embs_i, pads_i, att_i, noise_i.numpy())
    ok &= check("sample_actions chunk (2 cameras)", actions_numpy_i, actions_oracle_i)

    print(f"\n{'ALL PASS' if ok else 'SOME FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
