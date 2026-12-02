# openTPU on the Alveo U50

The Alveo U50 is an XCU50 (`xcu50-fsvh2104-2-e`) with 8 GB of HBM2 (~316 GB/s), two SLRs, PCIe
Gen3 x16, no DDR4 and no MIG. This directory is the port: the card's machine
(`targets/alveo-u50.toml`), the host stack's side of it, the pin constraints from AMD's board file,
and the HBM bitstream (`vivado/bd_wg_u50.tcl`, the top's `OTPU_WG_HBM` variant and the 2-SLR
floorplan).

| | |
|---|---|
| [docs/alveo_u50.md](../../docs/alveo_u50.md) | the card, the memory and clock plan, the bandwidth the two images can have, the resource budget, the block design, programming |
| [docs/alveo_u250.md](../../docs/alveo_u250.md) | the sister port this one copies: the same WG 8 slice on four DDR4 MIGs |
| [docs/bcu1525_wg.md](../../docs/bcu1525_wg.md) | the shared WG 8 design: the memory path, the clocks, the floorplan |
| [docs/targets.md](../../docs/targets.md) | the targets and their variants |

## What works today

- `opentpu.target.load("alveo-u50")`: S 1, 8 channels x 1 GiB, 128-byte beats, AW 33, 8 GiB,
  ARCH_HASH `0x945866b3`. Images compile against it offline (LFM2.5-230M 0.266 GiB, Qwen3.5-2B
  1.817 GiB).
- `make pins`: the PCIe lanes, reference clock, the card's 100 MHz CMC clock (the fabric clock)
  and PERST# from the installed `xilinx_u50_gen3x16_xdma_5_202210_1` board file.
- `make bd`: the block design (`bd_wg_u50.tcl`: XDMA Gen3 x16, `hbm:1.0`, the clock wizard, the
  four per-port SmartConnects, the resets, the SYSMON) and `validate_bd_design`.
- `make synth` / `make impl` / `make bit`: the 100 MHz image, through the BCU1525 WG flow.
  Synthesis: 452,430 LUTs (52 % of the part), 566,540 FFs, 1,504 DSPs, 416.5 BRAM36, 156 URAMs;
  `u_sys` 219,311 LUTs and `u_bd` 231,122 (XDMA, the HBM IP, four SmartConnects). Implementation
  (2026-12-02): `route_design` completes, **DRC 0 errors**, WNS **+0.002 ns** / WHS +0.008 ns
  (0 failing endpoints), `otpu.bit` 47,148,437 bytes. The 2 ps is the 300 MHz `sc_p1`
  SmartConnect's placement, not the slice (WNS 4.264 ns) — see `docs/alveo_u50.md` §6.4. No
  `.mcs`: the card's flash layout is unread (`OTPU_NO_MCS=1`).
- `make lint`: the target tests and the top's Verilator lint at the U50's defines.

## What is not here yet

- A card run: the U50 has no JTAG, so the only way in is `xbmgmt program` (persistent), and the
  recovery path has not been verified on this card. `docs/alveo_u50.md` section 7.
- The 512-bit channel bridge and per-channel HBM ports (v2, 153.6 GB/s); this image is the
  U250-parity bring-up (76.8 GB/s).

## Building

    make bd                            # the block design only (minutes)
    make synth                         # 100 MHz, JOBS 2, SYNTH_THREADS 4
    make impl                          # then build/vivado_alveo_u50_wg/otpu.bit

The committed `constraints/alveo_u50_wg_*.xdc` are `scripts/gen_pins.py`'s output for the installed
platform (`make pins` regenerates them; `U50_XSA=/path/to/hw.xsa` picks another).
