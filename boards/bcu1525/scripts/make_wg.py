#!/usr/bin/env python3
"""The BCU1525 WG build's generated inputs (targets/bcu1525-wg.toml; boards/bcu1525/vivado/
create_project_wg.tcl reads them from OUT):

    python3 boards/bcu1525/scripts/make_wg.py OUT [--core-mhz F] [--set K=V ...] [--slr N]
        [--rly N0,N1,N2,N3] [--target bcu1525-wg[:VARIANT] | bcu1525-s2[:VARIANT] [--plan a|b|c]]
        [--target bcu1525-x2:st16 --plan c]  # one S=2 card of the S=4 machine

OUT/otpu_bcu_wg_defines.vh: otpu_board's parameters (OTPU_BOARD, OTPU_WPOST .. OTPU_XSW: the
target's rtl_params with --set overrides, the arch knobs' with their ARCH_HASH, and BUILD_ID the
tree's commit: opentpu.host.boardmacro's board_params and board_defines; and
OTPU_WG_CAW, the channels' beat address bits from the target's channel_bytes, and OTPU_WG_BHW, the
pairs' bank-half window from the target's BHW: a channel's bytes, log2), a global include in
the project. OUT/wg_params.tcl: CORE_MHZ, CORE_KHZ (the block design's clock, an even integer
divide of its 1200 MHz VCO: acc_clk2x at half of it), RLY (channel j's bridge pipeline
otpu_hbm_ch N, DIMM j >> 1's --rly entry), WG_CAW (the same as OTPU_WG_CAW: the top's CAW and
bd_wg.tcl's DMA windows), BUILD_ID, ARCH_HASH and RTL, the target's sources in compile order
(opentpu.target sources).

--slr N (default 2): the slice's SLR (constraints/bcu1525_wg_floorplan.tcl's, OTPU_WG_SLR). C0 is
in SLR0, C1 and C2 in SLR1 (with PCIe), C3 in SLR2. --rly's default follows from it: a DIMM k
crossings from the slice 4 k + 1 stages, one in the slice's SLR 2 (at its edges). SLR2
(5,5,2 for C1-C3 and 9 for C0) leaves SLR1 to PCIe, C1, C2 and the DMA's interconnect: with the
slice there too it was 94.8% of its slices and failed timing on its 300 MHz paths (2026-10-28);
SLR1 gives 5,2,2,5.

--target bcu1525-s2 (two slices, two DIMMs each: docs/bcu1525_s2.md): --plan picks
the floorplan (bcu_fp.py; default c: slice 0 in SLR0 on C0 + C1, slice 1 in SLR2 on C2 + C3),
which sets the slices' SLRs (WG_SLRS, the floorplan's pblocks), DMAP (OTPU_WG_DMAP and WG_DMAP:
the DIMM slots' DIMMs; the floorplan's pipeline stages by SLR) and RLY (16 channels, 64 bits);
OTPU_WG_S and WG_S the slices. --slr and --rly are
the one slice's. Either target takes a variant (default the file's own): bcu1525-wg:bhw the
bank-half window (OTPU_WG_BHW, its CFG_HASH with BHW).

--target bcu1525-x2:st16 builds one card (NCARDS 2, S 2, PLATFORM 7, CFG_HASH E331F79C),
derived from the compiler's S=4 target before hashing. OTPU_WG_X2 enables the QSFP ports and
endpoint in the same WG top; WG_NCARDS enables the extra BD clock, Aurora IP and constraints.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from opentpu import target as T                    # noqa: E402
from opentpu.host import boardmacro as BM          # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bcu_fp                                      # noqa: E402

TARGET = "bcu1525-wg"
TARGETS = ("bcu1525-wg", "bcu1525-s2", "bcu1525-x2", "alveo-u250", "alveo-u50")
VCO_MHZ = 1200                                     # bd_wg.tcl's clock wizard

# The cards (the targets' [platform] board). dimm_slr: DIMM C0 .. C3's SLRs (rly_for's, the
# floorplan's); slrs: --slr's; part (create_project_wg.tcl's PART); cons: the constraint
# directory (gen_wg_pins.py's and create_project_wg.tcl's); xdc: the board's constraint files'
# prefix (WG_XDC: <xdc>_wg_pins.xdc, _wg_clocks.xdc, _wg_floorplan.tcl, _wg_top.tcl); top: the
# RTL top; the MIG's DIMM (bd_wg.tcl's MIG_CFG) and its AXI address width (the same as the top's
# MAW: make_wg checks it); nslr: the part's SLRs (the top's DCIRESETs, OTPU_WG_SLRS). no_bmc: the
# card has no LEDs, USB UART or BMC UART (OTPU_WG_NOBMC). bd: the block design (default
# boards/bcu1525/vivado/bd_wg.tcl); hbm: the Alveo U50 (no MIG; OTPU_WG_HBM, WG_HBM 1, and
# WG_PLACE_PRE empty: no clk300_1 BUFG to place).
BOARDS = {
    # the VCU1525 (BCU1525): VU9P, three SLRs; C1 and C2 in SLR1 with PCIe; four 8 GB UDIMMs
    "bcu1525-wg": dict(part="xcvu9p-fsgd2104-2L-e", cons="boards/bcu1525/constraints",
                       xdc="bcu1525", top="otpu_fpga_top_bcu_wg", dimm_slr=(0, 1, 1, 2), slrs=(0, 1, 2),
                       nslr=3, mcs_addr="0x0",
                       mig=dict(mem_type="UDIMMs", mem_part="MTA8ATF1G64AZ-2G3",
                                data_w=64, dm="DM_NO_DBI", ecc="false", axi_aw=33),
                       no_bmc=False),
    # the Alveo U250: VU13P, four SLRs, one DIMM each (C0 SLR0, C1 SLR1, C2 SLR2, C3 SLR3);
    # four 16 GB x4 ECC RDIMMs (72 data bits, no DM), the MIG's AXI at 34 bits
    "alveo-u250": dict(part="xcu250-figd2104-2L-e", cons="boards/alveo-u250/constraints",
                       xdc="alveo_u250", top="otpu_fpga_top_bcu_wg", dimm_slr=(0, 1, 2, 3), slrs=(0, 1, 2, 3),
                       nslr=4, mcs_addr="0x01002000",
                       mig=dict(mem_type="RDIMMs", mem_part="MTA18ASF2G72PZ-2G3",
                                data_w=72, dm="NONE", ecc="true", axi_aw=34),
                       no_bmc=True),
    # the Alveo U50: XCU50, two SLRs (HBM2 and PCIe in SLR0), 8 GB of HBM2 through AMD's "hbm"
    # IP (no MIG and no DDR4), the first image's slice in SLR1. bd_wg_u50.tcl is the block
    # design; the "mig" entry is only the AXI address width (33) and no ECC. mcs_addr is the
    # U250's and unused: the U50 build sets OTPU_NO_MCS=1 (its flash layout is unread;
    # docs/alveo_u50.md section 7).
    "alveo-u50": dict(part="xcu50-fsvh2104-2-e", cons="boards/alveo-u50/constraints",
                      xdc="alveo_u50", top="otpu_fpga_top_bcu_wg", dimm_slr=(0, 0, 0, 0), slrs=(0, 1),
                      slr=1, nslr=2, mcs_addr="0x01002000", hbm=True,
                      bd="boards/alveo-u50/vivado/bd_wg_u50.tcl",
                      mig=dict(mem_type="HBM2", mem_part="-", data_w=64, dm="NONE",
                               ecc="false", axi_aw=33),
                      no_bmc=True),
}


def core_khz(mhz: float) -> int:
    div = round(VCO_MHZ / mhz)
    if div % 2 or abs(VCO_MHZ / div - mhz) > 0.01:
        raise SystemExit(f"make_wg.py: {mhz} MHz is no even divide of the {VCO_MHZ} MHz VCO "
                         f"(acc_clk2x at half the divide): 100 (12), 150 (8), 120 (10) ..")
    return round(VCO_MHZ * 1000 / div)


def rly_for(slr: int, dimm_slr: tuple[int, ...] = (0, 1, 1, 2)) -> list[int]:
    """Each DIMM's bridge pipelines with the slice in SLR slr."""
    return [4 * abs(slr - d) + 1 if d != slr else 2 for d in dimm_slr]


def caw(channel_bytes: int, beat_bytes: int, s: int = 1, axi_aw: int = 33) -> int:
    """The channels' beat address bits: 22 (512 MiB a channel) .. 25 (4 GiB, all of an 8 GB DIMM's
    half; 26, 16 GB DIMMs, needs a MIG whose AXI is 34 bits: bd_wg.tcl, the U250). At s 2 a
    DIMM holds four: one bit fewer. The cap is the MIG's AXI address width less the byte offset
    and the channel's bit (2 s channels a DIMM)."""
    n = (channel_bytes // beat_bytes - 1).bit_length()
    top = axi_aw - 7 - (2 * s).bit_length() + 1
    if channel_bytes != beat_bytes << n or not 22 <= n <= top:
        raise SystemExit(f"make_wg.py: channel_bytes {channel_bytes}: 2^22 .. 2^{top} beats of "
                         f"{beat_bytes} bytes ({2 * s} channels a DIMM, MIG AXI {axi_aw} bits)")
    return n


def rly(per_dimm: list[int], nch: int) -> int:
    """RLY's bits: channel j's N in RLY[4 j +: 4], DIMM j >> 1's."""
    if len(per_dimm) != nch // 2 or any(not 0 <= n <= 15 for n in per_dimm):
        raise SystemExit(f"make_wg.py: --rly {per_dimm}: {nch // 2} entries of 0 .. 15")
    return sum(per_dimm[j >> 1] << (4 * j) for j in range(nch))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--core-mhz", type=float)
    ap.add_argument("--set", action="append", default=[], metavar="K=V")
    ap.add_argument("--slr", type=int, default=None,
                    help="the slice's SLR (bcu1525-wg 0-2, alveo-u250 0-3, alveo-u50 0-1; "
                         "the board's default)")
    ap.add_argument("--rly", help="N0,N1,N2,N3 (default: --slr's)")
    ap.add_argument("--target", default=TARGET,
                    help=f"{' or '.join(TARGETS)}, or a variant ({TARGET}:bhw)")
    ap.add_argument("--plan", choices=sorted(bcu_fp.FLOORPLANS),
                    help="bcu1525-s2's floorplan (bcu_fp.py; default c)")
    a = ap.parse_args()
    if a.target.partition(":")[0] not in TARGETS:
        raise SystemExit(f"make_wg.py: --target {a.target}: {' or '.join(TARGETS)}, or a variant "
                         f"of it")
    t = T.load(a.target)
    bd = BOARDS[t.platform["board"]]
    if a.slr is None:
        a.slr = bd.get("slr", 2)
    if a.slr not in bd["slrs"]:
        raise SystemExit(f"make_wg.py: --slr {a.slr}: {t.platform['board']}'s SLRs are "
                         f"{', '.join(map(str, bd['slrs']))}")
    sets = dict(kv.split("=", 1) for kv in a.set)
    ncards = T.cards(t)
    # The compiler target is the whole machine. Build one card, including its hash, from the
    # local slice count BEFORE board_params hashes it (x2-sw's per-card contract). Never emit
    # the machine's S=4 hash and then override the RTL's S. S/PLATFORM are wiring, not --set knobs.
    if ncards > 1:
        if ncards != 2 or t.arch["S"] != 4 or {"S", "PLATFORM"} & sets.keys():
            raise SystemExit("make_wg.py: x2 requires two cards, four global slices, no S/PLATFORM override")
        t = replace(t, arch=dict(t.arch, S=t.arch["S"] // ncards))
        if a.plan not in (None, "c"):
            raise SystemExit("make_wg.py: x2 uses plan c (the hub in SLR1)")
    ns = int(T.rtl_params(t)["S"])
    bp = BM.board_params(t, ns * t.platform["channels_per_slice"], t.platform["beat_bytes"],
                              sets)
    if bp["S"] not in (1, 2):
        raise SystemExit(f"make_wg.py: {a.target} at S {bp['S']}: the top has one or two slices")
    mhz = a.core_mhz or float(t.platform["core_mhz"])
    khz = core_khz(mhz)
    mig = bd["mig"]
    cw = caw(t.platform["channel_bytes"], t.platform["beat_bytes"], bp["S"], mig["axi_aw"])
    # the top's MAW (otpu_fpga_top_bcu_wg: CL = CAW + 7, DL = CL + log2(2 S), MAW = max(DL, 33))
    # must be the MIG's AXI address width: bd_wg.tcl's windows and ports take it
    maw = max(cw + 7 + (2 * bp["S"]).bit_length() - 1, 33)
    if maw != mig["axi_aw"]:
        raise SystemExit(f"make_wg.py: CAW {cw} at S {bp['S']} gives MAW {maw}, the MIG's AXI "
                         f"{mig['axi_aw']} bits")
    if bp["S"] == 1:
        if a.plan:
            raise SystemExit(f"make_wg.py: --plan is bcu1525-s2's (two slices), {a.target} has one")
        r = rly([int(n) for n in a.rly.split(",")] if a.rly else rly_for(a.slr, bd["dimm_slr"]),
                bp["NCH"])
        slrs, dmap, fp = (a.slr,), 0xE4, ""
    else:
        if a.rly or a.slr != 2:
            raise SystemExit("make_wg.py: --slr / --rly are one slice's; two slices take --plan")
        pl = bcu_fp.plan(a.plan or "c", bp["NCH"])
        r, slrs, dmap, fp = pl["rly"], pl["slr"], pl["dmap"], pl["fp"]
    rw = 32 * bp["S"]
    bhw = t.arch["BHW"] and t.arch["BHW"] - (t.platform["channels_per_slice"] - 1).bit_length()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "otpu_bcu_wg_defines.vh").write_text(
        "// written by boards/bcu1525/scripts/make_wg.py\n"
        "`ifndef OTPU_BCU_WG_DEFINES\n`define OTPU_BCU_WG_DEFINES\n"
        f"{BM.board_defines(bp)}`define OTPU_WG_CAW {cw}\n`define OTPU_WG_BHW {bhw}\n"
        f"`define OTPU_WG_S {bp['S']}\n`define OTPU_WG_SLRS {bd['nslr']}\n"
        f"`define OTPU_WG_DMAP 8'h{dmap:02X}\n"
        + ("`define OTPU_WG_ECC\n" if mig["data_w"] == 72 else "")
        + ("`define OTPU_WG_NOBMC\n" if bd["no_bmc"] else "")
        # the HBM variant of the top (the Alveo U50: no DDR4 pins, no MIG, no hmux)
        + ("`define OTPU_WG_HBM\n" if bd.get("hbm") else "")
        # the image's identity for the governor (answered in SAFE: otpu_bcu_gov's IMAGE words)
        + f"`define OTPU_WG_PLATFORM {int(bp['PLATFORM'])}\n"
        f"`define OTPU_WG_CFG_HASH 32'h{bp['ARCH_HASH']:08X}\n"
        f"`define OTPU_WG_BUILD_ID 32'h{bp['BUILD_ID']:08X}\n`endif\n")
    if ncards > 1:
        vh = a.out / "otpu_bcu_wg_defines.vh"
        vh.write_text(vh.read_text().replace("`endif\n",
            f"`define OTPU_WG_X2\n`define OTPU_WG_HASH 32'h{bp['ARCH_HASH']:08X}\n`endif\n"))
    rtl = " ".join(f"rtl/{f}" for f in T.sources(t))
    (a.out / "wg_params.tcl").write_text(
        "# written by boards/bcu1525/scripts/make_wg.py\n"
        f"set CORE_MHZ {mhz:g}\nset CORE_KHZ {khz}\nset RLY {r:0{rw // 4}x}\nset WG_SLR {slrs[0]}\n"
        f"set WG_S {bp['S']}\nset WG_SLRS [list {' '.join(map(str, slrs))}]\nset WG_PLAN {fp or '-'}\n"
        f"set WG_DMAP {dmap:02X}\nset WG_CAW {cw}\n"
        + f"set WG_PART {bd['part']}\nset WG_CONS {bd['cons']}\nset WG_XDC {bd['xdc']}\n"
        + f"set WG_TOP {bd['top']}\n"
        + f"set WG_BD {bd.get('bd', 'boards/bcu1525/vivado/bd_wg.tcl')}\n"
        + f"set WG_HBM {1 if bd.get('hbm') else 0}\n"
        + ("set WG_PLACE_PRE \"\"\n" if bd.get("hbm") else "")
        + f"set WG_BOARD {t.platform['board']}\nset WG_MAW {mig['axi_aw']}\n"
        + f"set WG_MEM_TYPE {mig['mem_type']}\nset WG_MEM_PART {mig['mem_part']}\n"
        + f"set WG_DATA_W {mig['data_w']}\nset WG_DM {mig['dm']}\nset WG_ECC {mig['ecc']}\n"
        # where the shell bitstream goes in the configuration flash: the BCU1525's at 0, the
        # Alveo U250's behind the write-protected golden at 0x01002000 (XRT's guard address)
        + f"set WG_MCS_ADDR {bd['mcs_addr']}\n"
        + f"set BUILD_ID {bp['BUILD_ID']:08x}\nset ARCH_HASH {bp['ARCH_HASH']:08x}\n"
        f"set WG_NCARDS {ncards}\n"
        f"set RTL [list {rtl}]\n")
    where = (f"slice in SLR{slrs[0]}" if bp["S"] == 1 else
             f"floorplan {fp}: slices in SLR{slrs[0]} and SLR{slrs[1]}, DMAP 8'h{dmap:02X}")
    print(f"make_wg: {a.out}: {a.target}, core {khz} kHz, {where}, RLY {rw}'h{r:0{rw // 4}x}, CAW {cw}, BHW {bhw}, BUILD_ID {bp['BUILD_ID']:08x}, "
          f"ARCH_HASH {bp['ARCH_HASH']:08x}, MCOLS {bp['MCOLS']} WG {bp['WG']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
