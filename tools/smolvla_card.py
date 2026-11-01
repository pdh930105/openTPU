"""The card side of SmolVLA against the numpy fp32 reference (and, with --hf, lerobot's torch
policy): the real bicmol/smolvla-libero checkpoint through the whole pipeline on the ISA
simulator -- the SigLIP tower and the connector per camera, the prefix's composition and text
stack (its K/V caches read back), the expert's cross layers and the flow's ten Euler steps --
at the deployment's sizes (two 512x512 cameras, a 48-token instruction, a 177-row prefix, a
50-row chunk). The device runs int8 weights and operands, so every stage's distance from the
fp32 reference is the quantization's cost; the oracle's torch policy is the same inputs'
ground truth. (The engine's queue is the unit tests': this drives the stages, comparing each.)

    uv sync --extra smolvla
    HF_HUB_OFFLINE=1 .venv/bin/python tools/smolvla_card.py [--cameras 2] [--no-hf] [--seed 42]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opentpu.isasim import board_config                      # noqa: E402
from opentpu.llm.qwen3 import IsaBackend                     # noqa: E402
from opentpu.llm.smolvla import (Expert, Image, Policy, Prefix, Reference, Spec,  # noqa: E402
                                 TextStack, VisionReference, VisionSpec,
                                 k_scale_bytes, load_weights, prepare_images)

HUB = Path.home() / ".cache" / "huggingface" / "hub"
POLICY_DIR = sorted((HUB / "models--bicmol--smolvla-libero/snapshots").glob("*"))[-1]
VLM_DIR = sorted((HUB / "models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots")
                 .glob("*"))[-1]


def cos(got, want):
    """Every row's cosine of [n, d] against [n, d]."""
    return (got * want).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(want, axis=-1)


def report(name, got, want, tol, mean=False):
    """One stage's comparison: the rows' cosine's minimum (or mean) and the largest relative
    difference. Returns whether it passed."""
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    c = cos(got, want)
    rel = np.abs(got - want).max() / max(np.abs(want).max(), 1e-30)
    v = float(c.mean()) if mean else float(c.min())
    ok = v >= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name:34s} cos {v:.4f} ({'mean' if mean else 'min'})"
          f"  rows<0.99 {int((c < 0.99).sum())}/{c.size}  rel {rel:.2e}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", type=int, default=2)
    ap.add_argument("--no-hf", action="store_true", help="skip the lerobot oracle")
    ap.add_argument("--seed", type=int, default=42)
    kw = ap.parse_args()
    t0 = time.time()
    spec = Spec.from_hf(POLICY_DIR, VLM_DIR)
    vs = VisionSpec.from_hf(POLICY_DIR, VLM_DIR)
    W = load_weights(POLICY_DIR, VLM_DIR)
    print(f"checkpoint {POLICY_DIR}\nvlm {VLM_DIR}")
    print(f"spec: hidden {spec.hidden}, expert {spec.expert_hidden}, layers {spec.layers}, "
          f"chunk {spec.chunk}, steps {spec.steps}, cameras {kw.cameras}")
    cfg = board_config()
    t = time.time()
    im = Image(spec, cfg, W, cap=512, vision=vs, rows=256, npatch=1024)
    print(f"image placed {time.time() - t:.1f}s: {im.nbytes / 2**20:.1f} MiB of the card's "
          f"{cfg.DRAM_BYTES / 2**20:.0f} MiB (weights {im.weight_bytes() / 2**20:.1f}, "
          f"caches {im.kv_bytes / 2**20:.1f})")
    t = time.time()
    be = IsaBackend(cfg, [im.build(W)])
    print(f"built and loaded {time.time() - t:.1f}s")
    pol = Policy(im, be, W, resize=(512, 512))

    rng = np.random.default_rng(kw.seed)
    imgs = [rng.uniform(0.0, 1.0, (1, 3, 512, 512)).astype(np.float32)
            for _ in range(kw.cameras)]
    lang = rng.integers(0, 49280, (1, spec.lang_len))
    lpad = np.ones((1, spec.lang_len), bool)
    state = rng.normal(size=(1, spec.state_dim)).astype(np.float32)
    noise = rng.normal(size=(spec.chunk, spec.action_dim)).astype(np.float32)
    pre = [prepare_images([x], (512, 512))[0] for x in imgs]

    ok = True
    # -- the tower and the connector, a camera at a time (the card vs the fp32 reference) --
    vref = VisionReference(vs, W)
    rows = []
    for i, x in enumerate(imgs):
        t = time.time()
        got = pol.vision.encode(be, *pol.camera(x))
        rows.append(got)
        print(f"tower camera {i} {time.time() - t:.0f}s", end="  ")
        ok &= report(f"tower camera {i}", got, vref.forward(pre[i][None])[0], 0.99, mean=True)

    # -- the prefix: compose, the text stack, the caches read back --
    batch = [r[None] for r in rows]            # (compose/embed_prefix's [B, nvis, hidden])
    t = time.time()
    L, pad, att, pos = Prefix(im).compose(be, W, lang, lpad, state, batch)
    TextStack(im).run(be, L)
    print(f"prefix composed and run {time.time() - t:.0f}s (L {L})")
    ref = Reference(spec, W)
    embs, rpad, ratt = ref.embed_prefix(lang, lpad, state, images=batch)
    t = time.time()
    cache, _ = ref.prefix(embs, rpad, ratt)
    print(f"reference prefix {time.time() - t:.0f}s")
    ksb = k_scale_bytes(im.dp, cfg.D)
    worst = 1.0
    for li in range(spec.layers):
        K = np.zeros((spec.kv_heads, L, spec.head), np.float32)
        for h in range(spec.kv_heads):
            e = im.kv[li].heads[h]
            k = be.read(0, e["k"], im.cap * im.dp).view(np.int8).reshape(im.cap, im.dp)
            ks = be.read(0, e["ks"], im.cap * ksb).view(np.float32)
            K[h] = k[:L, :spec.head].astype(np.float32) * ks[:L, None]
        worst = min(worst, float(cos(K, cache[li][0][0].transpose(1, 0, 2)).min()))
    print(f"{'PASS' if worst >= 0.998 else 'FAIL'}  prefix caches K (16 layers)      "
          f"cos {worst:.4f} (min)")
    ok &= worst >= 0.998

    # -- the flow: the expert's cross layers once, its ten Euler steps, the chunk --
    ex = Expert(im)
    ex.prepare(be, L)
    t = time.time()
    got = ex.sample(be, L, noise)
    print(f"expert sample {time.time() - t:.0f}s (the flow's 18 programs x 10 steps)")
    want = ref.sample_actions(embs, rpad, ratt, noise[None])[0]
    ok &= report("sample_actions chunk", got, want, 0.99)

    # -- the oracle: lerobot's torch policy on the same inputs --
    if not kw.no_hf:
        import torch
        torch.set_grad_enabled(False)
        from lerobot.policies.smolvla import SmolVLAPolicy               # noqa: E402
        policy = SmolVLAPolicy.from_pretrained(POLICY_DIR).to("cpu")
        policy.model.float()
        t_img = [torch.as_tensor(x) for x in pre]
        t = time.time()
        o = policy.model.sample_actions([x.unsqueeze(0) for x in t_img],
                                        [torch.ones(1, dtype=torch.bool)] * len(t_img),
                                        torch.as_tensor(lang), torch.as_tensor(lpad),
                                        state=torch.as_tensor(state),
                                        noise=torch.as_tensor(noise[None]))
        print(f"oracle sample {time.time() - t:.0f}s")
        ok &= report("oracle (torch) chunk", got, o.numpy()[0], 0.99)

    print(f"\ntotal {time.time() - t0:.0f}s")
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
