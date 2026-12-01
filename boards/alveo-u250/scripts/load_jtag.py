#!/usr/bin/env python3
"""The U250's image over its micro-USB JTAG port: volatile, the configuration flash is not written.

    PYTHONPATH=. python3 boards/alveo-u250/scripts/load_jtag.py --bit build/vivado_alveo_u250_wg/otpu.bit
    ... --list          # the hardware targets and devices, and the loaded image's DONE per SLR
    ... --mon           # the SYSMON over JTAG after programming (C, V)
    ... --boot          # JPROGRAM: put the flash's image back (the way out of a bad load)

The U250's JTAG is the micro-USB port's FT4232HQ (it enumerates as Xilinx, 0403:6011;
opentpu/host/pcie/60-otpu.rules lets a normal user open it). Vivado names the device after the
Alveo part, xcu250_0 (PART xcu250), not xcvu13p. `--serial` is a substring of the hardware
target's name (the FT4232HQ's serial; default $OTPU_JTAG_SERIAL, else the first target). The image is
programmed with PROGRAM.FILE / program_hw_devices, the same as the BCU1525's wg_bringup.py load.

A volatile load leaves the flash alone: cycling the card's power, or `--boot` (JPROGRAM, the
flash's image), restores whatever the flash holds. After programming, the card's own XDMA endpoint
has to enumerate (the bitstream owns PCIe): `sudo otpu-setup --rescan`, then `otpu-setup --check`,
then otpu-selftest. The image's jtag_axi_0/1 also answer over JTAG (the registers through the
former), which is how bring-up can look at a card whose PCIe link has not come up. The U250's
DIMMs have ECC and four channels, so JtagTransport (the UDIMM board's bases, no ECC) is not its
transport; the PCIe one is.

Writes OUT/vivado.log (Vivado's own output, --out).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from opentpu.host.jtagaxi import JtagAxi, JtagAxiError   # noqa: E402

PART = "xcu250*"
OUT = Path("build/alveo_u250_jtag")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="load_jtag",
                                 description="load the U250's bitstream over micro-USB JTAG (volatile)")
    ap.add_argument("--bit", help="the bitstream (no --list/--boot: required)")
    ap.add_argument("--serial", default=os.environ.get("OTPU_JTAG_SERIAL"),
                    help="substring of the hardware target's name (default $OTPU_JTAG_SERIAL)")
    ap.add_argument("--list", action="store_true", help="the targets, devices and DONE only")
    ap.add_argument("--mon", action="store_true", help="the SYSMON over JTAG after programming")
    ap.add_argument("--boot", action="store_true", help="JPROGRAM: boot the flash's image")
    ap.add_argument("--out", type=Path, default=OUT, help=f"log directory (default {OUT})")
    ap.add_argument("--timeout", type=float, default=3600.0,
                    help="seconds allowed for programming (default 3600)")
    a = ap.parse_args(argv)
    if not (a.list or a.boot or a.bit):
        ap.error("--bit (or --list / --boot)")

    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "vivado.log"
    try:
        t = JtagAxi(a.serial or "", part=PART, board="alveo-u250", log=log)
    except JtagAxiError as e:
        print(f"load_jtag: {e}\n  (is the micro-USB cable in, and the card powered? "
              f"Vivado's log: {log})", file=sys.stderr)
        return 1
    print("target:", t.target[0] if t.target else "?", "| devices:", " ".join(t.devices()))
    if a.boot:
        t.boot()
        print("boot: the flash's image (JPROGRAM) requested")
    if a.bit:
        n = t.program(a.bit, a.timeout)
        print(f"programmed {a.bit}: {n} JTAG-to-AXI cores")
    if a.list or a.bit or a.boot:
        print("DONE per SLR:", " ".join(str(d) for d in t.done()))
    if a.mon:
        print("SYSMON:", " ".join(f"{k}={v}" for k, v in t.mon().items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
