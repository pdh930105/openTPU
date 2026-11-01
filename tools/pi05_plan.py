#!/usr/bin/env python3
"""π0.5's card plan (opentpu/llm/pi05.py's Placement) against an openTPU target: the
checkpoint's inventory (812 tensors, the wrapper's `model.` and
`model.paligemma_with_expert.` stripped), the stages' tensors and sizes, the design's
K-chunk paddings, the DRAM fit per uniform format, and what the host may keep off the
card (the tied embedding table, the expert's unused `lm_head`).

π0.5 does not fit the production card: 3.354 B parameters are 6,632 MiB of bf16 against
the YPCB-00338's 4 GiB (int8 is the card's only uniform fit, 3,536 MiB). The plan's
design point is therefore a **hypothetical 8 GiB card** (`--dram-gib 8`) with the m8 MXU
(`--mcols 8`): π0.5's 8:1 GQA needs the 8 columns, and bf16 then fits with ~1.5 GiB of
headroom for the activations, the prefix's K/V cache (968 rows x 18 layers) and TMEM.

    HF_HUB_OFFLINE=1 .venv/bin/python tools/pi05_plan.py      # uv sync --extra smolvla
    ... [--policy DIR] [--vlm DIR] [--target ypcb-00338] [--format bf16]
        [--dram-gib 8] [--mcols 8] [--slot-bytes N] [--pads]
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opentpu.isasim import Config                     # noqa: E402
from opentpu.llm.pi05 import (FORMAT_BITS, PALIGEMMA_HUB, Placement,  # noqa: E402
                              Spec, VisionSpec)
from opentpu.llm.smolvla import default_cfg, hf_snapshot   # noqa: E402
from opentpu.llm import model_dir                     # noqa: E402

MiB = 1 << 20
GiB = 1 << 30


def cfg_from_target(name: str | None) -> Config:
    """A target name's opentpu design (targets/<name>.toml's arch), the environment's
    current one when `name` is None."""
    if name is None:
        return default_cfg()
    raw = tomllib.loads((ROOT / "targets" / f"{name}.toml").read_text())
    fields = {k: v for k, v in raw["arch"].items() if k in Config.__dataclass_fields__}
    return Config(**fields)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=model_dir("pi05-libero"))
    ap.add_argument("--vlm", default=None, help="PaliGemma's config dir (default: the hub)")
    ap.add_argument("--target", default=None, help="a targets/*.toml name (default: the current)")
    ap.add_argument("--format", default="bf16", choices=sorted(FORMAT_BITS))
    ap.add_argument("--dram-gib", type=int, default=8,
                    help="the design's DRAM per slice in GiB (default 8: the assumed card,"
                         " not the YPCB-00338's 4)")
    ap.add_argument("--mcols", type=int, default=8,
                    help="the MXU's columns (default 8: π0.5's query group is 8:1)")
    ap.add_argument("--slot-bytes", type=int, default=1712128,
                    help="a staged piece's bytes (qwen35-35b's fp4 slot)")
    ap.add_argument("--pads", action="store_true", help="every tensor's padded K printed")
    a = ap.parse_args()

    policy = a.policy
    if str(policy).startswith("hf:"):
        policy = hf_snapshot(policy[3:])
    vlm = a.vlm or hf_snapshot(PALIGEMMA_HUB)

    cfg = cfg_from_target(a.target)
    cfg = dataclasses.replace(cfg, DRAM_BYTES=a.dram_gib * GiB, MCOLS=a.mcols)
    spec, vision = Spec.from_hf(policy), VisionSpec.from_hf(vlm)
    print(f"policy {policy}\npaligemma config {vlm}")
    print(f"target cfg: S {cfg.S}, D {cfg.D}, MCOLS {cfg.MCOLS}, ACT {cfg.ACT_BLOCKS} blocks"
          f" x D {cfg.D}, DRAM {cfg.DRAM_BYTES >> 30} GiB x {cfg.S}")
    print(f"spec: hidden {spec.hidden}, expert {spec.expert_hidden}, layers {spec.layers}"
          f", chunk {spec.chunk}, steps {spec.steps}, prefix {spec.prefix_len}"
          f", actions {spec.action_dim}, group {spec.group}")
    print(f"tower: hidden {vision.hidden}, {vision.layers} layers, {vision.heads} heads"
          f" x {vision.head} (D {cfg.D}), {vision.tokens} tokens a camera")
    try:
        spec.check(cfg, vision)
        print("check: OK (the plan's paddings place every tensor)")
    except ValueError as e:
        print(f"check: {e}")
        print("       (the m8 MXU and 8 GiB are the plan's assumed design point; a target"
              " that cannot hold π0.5 still prints its inventory below)")

    pl = Placement.from_checkpoint(policy, wformat=a.format, cfg=cfg)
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

    cap = cfg.S * cfg.DRAM_BYTES
    host = pl.host_embed_bytes()
    print(f"\nthe DRAM fit (wformat {a.format}):")
    print(f"  placed {pl.placed_bytes() / MiB:.1f} MiB of {cap / MiB:.0f} MiB"
          f" ({pl.placed_bytes() / cap:.1%}), headroom {(cap - pl.placed_bytes()) / MiB:.1f} MiB")
    print(f"  with the tied embedding table on the host ({host / MiB:.1f} MiB):"
          f" {(pl.placed_bytes() - host) / MiB:.1f} MiB"
          f" ({(pl.placed_bytes() - host) / cap:.1%})")
    print(f"  dropped: {', '.join(f'{n} ({_mib(policy, n):.1f} MiB)' for n in pl.dropped)}"
          f" -- the expert never reads its lm_head")

    print("\nthe DRAM fit per uniform format (this design):")
    for fmt in sorted(FORMAT_BITS):
        p = Placement.from_checkpoint(policy, wformat=fmt, cfg=cfg)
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


def _mib(policy, name: str) -> float:
    """A tensor's native size in MiB, from the checkpoint's header."""
    from opentpu.llm.pi05 import _policy_file, read_safetensors_headers
    from opentpu.llm.smolvla import NATIVE_BITS
    for n, (shape, dtype, _b) in read_safetensors_headers(_policy_file(policy)).items():
        if n.endswith(name):
            elems = 1
            for d in shape:
                elems *= d
            return elems * NATIVE_BITS[dtype] / 8 / MiB
    return 0.0


if __name__ == "__main__":
    sys.exit(main())
