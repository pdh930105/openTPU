#!/usr/bin/env python3
"""SmolVLA's card plan (ops/smolvla.py's Placement) against an openTPU target: the fused
checkpoint's inventory (bicmol's checkpoints first, the policy's overlays over it), the
stages' tensors and sizes, the design's K-chunk paddings (the plan heals every width that
does not divide, e.g. the expert's 720 -> 768), the DRAM fit per uniform format and what
staging would cut into expert slot pieces.

    HF_HUB_OFFLINE=1 .venv/bin/python tools/smolvla_plan.py      # uv sync --extra smolvla
    ... [--policy DIR] [--vlm DIR] [--target ypcb-00338] [--format bf16]
        [--slot-bytes N]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opentpu.isasim import Config                     # noqa: E402
from opentpu.llm.smolvla import (FORMAT_BITS, Placement, Spec, VisionSpec,  # noqa: E402
                                default_cfg, hf_snapshot)
from opentpu.llm import MODELS, model_dir             # noqa: E402


def cfg_from_target(name: str | None) -> Config:
    """A target name's opentpu design (targets/<name>.toml's arch), the environment's
    current one when `name` is None."""
    cfg = default_cfg()
    if name is None:
        return cfg
    fields = {f: v for f, v in opentpu_arch(name).items()}
    return Config(**fields)


def opentpu_arch(name: str) -> dict:
    """targets/<name>.toml's [arch] fields, what programs depend on."""
    import tomllib
    path = ROOT / "targets" / f"{name}.toml"
    raw = tomllib.loads(path.read_text())
    return {k: v for k, v in raw["arch"].items()
            if k in (*Config.__dataclass_fields__,)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=model_dir("smolvla-libero"))
    ap.add_argument("--vlm", default=None)
    ap.add_argument("--target", default=None, help="a targets/*.toml name (default: the current)")
    ap.add_argument("--format", default="bf16", choices=sorted(FORMAT_BITS))
    ap.add_argument("--slot-bytes", type=int, default=1712128,
                    help="an expert slot's bytes for the pieces (qwen35-35b's fp4 slot)")
    ap.add_argument("--pads", action="store_true", help="every tensor's padded K printed")
    a = ap.parse_args()

    policy, vlm = a.policy, a.vlm
    if vlm is None and str(policy).startswith("hf:"):
        policy = hf_snapshot(policy[3:])
    vlm = vlm or hf_snapshot(vlm_name(policy))

    cfg = cfg_from_target(a.target)
    pl = Placement.from_checkpoint(policy, vlm, wformat=a.format, cfg=cfg)
    spec = Spec.from_hf(policy, vlm)
    vision = VisionSpec.from_hf(policy, vlm)
    print(f"policy {policy}\nvlm    {vlm}")
    print(f"target cfg: S {cfg.S}, D {cfg.D}, MCOLS {cfg.MCOLS}, ACT {cfg.ACT_BLOCKS} blocks"
          f" x D {cfg.D}, DRAM {cfg.DRAM_BYTES >> 30} GiB x {cfg.S}")
    print(f"spec: hidden {spec.hidden}, expert {spec.expert_hidden}, layers {spec.layers},"
          f" chunk {spec.chunk}, steps {spec.steps}")
    try:
        spec.check(cfg, vision)
        print("check: OK (the plan's paddings place every tensor)")
    except ValueError as e:
        print(f"check: {e}")
        return 1

    MiB = 1 << 20
    print(f"\n{'stage':10s} {'tensors':>7s} {'MiB native':>11s} {'MiB placed':>11s}"
          f" {'padded':>6s} {'pieces':>6s}")
    for st in pl.stages:
        ts = pl.stage(st)
        padded = sum(len(t.shape) > 1 and t.k != t.shape[-1] for t in ts)
        pieces = sum(n for _n, n, _r in pl.pieces(a.slot_bytes, (st,)))
        print(f"{st:10s} {len(ts):7d} {sum(t.native_bytes() for t in ts) / MiB:11.1f}"
              f" {sum(t.bytes() for t in ts) / MiB:11.1f} {padded:6d} {pieces:6d}")
    print(f"{'total':10s} {len(pl.tensors):7d} {pl.native_bytes() / MiB:11.1f}"
          f" {pl.placed_bytes() / MiB:11.1f} {len(pl.pads):6d}"
          f" {sum(n for _n, n, _r in pl.pieces(a.slot_bytes)):6d}")

    print("\nthe DRAM fit per uniform format (this design):")
    for fmt in sorted(FORMAT_BITS):
        p = Placement.from_checkpoint(policy, vlm, wformat=fmt, cfg=cfg)
        print(f"  {fmt:5s} placed {p.placed_bytes() / MiB:8.1f} MiB"
              f"  per slice {p.placed_bytes() / MiB / cfg.S:8.1f} MiB"
              f"  fits {str(p.fits()).lower()}")

    print(f"\npadded K widths (wformat {a.format}, chunk S*D = {cfg.S * cfg.D}):")
    pairs = {}
    for name, (k, kpad) in pl.pads.items():
        pairs[(k, kpad)] = pairs.get((k, kpad), 0) + 1
    for (k, kpad), n in sorted(pairs.items()):
        print(f"  {k} -> {kpad}: {n} tensor{'s' if n > 1 else ''}")
    if a.pads:
        print("  the tensors padded:")
        for name, (k, kpad) in sorted(pl.pads.items()):
            print(f"    {name}: {k} -> {kpad}")
    return 0


def vlm_name(policy) -> str:
    """A policy dir's config's `vlm_model_name`."""
    import json
    return json.loads((Path(policy) / "config.json").read_text())["vlm_model_name"]


if __name__ == "__main__":
    sys.exit(main())
