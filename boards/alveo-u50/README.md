# openTPU on the Alveo U50

The Alveo U50 is an XCU50 (`xcu50-fsvh2104-2-e`) with 8 GB of HBM2 (~316 GB/s), two SLRs, PCIe
Gen3 x16, no DDR4 and no MIG. This directory is the port's first stage: the card's machine
(`targets/alveo-u50.toml`), the host stack's side of it, and the pin constraints from AMD's board
file. The bitstream (the HBM block design, the top's `OTPU_WG_HBM` variant and the 2-SLR
floorplan) is the next stage.

| | |
|---|---|
| [docs/alveo_u50.md](../../docs/alveo_u50.md) | the card, the memory and clock plan, the bandwidth the two images can have, the resource budget, what the bitstream still needs |
| [docs/alveo_u250.md](../../docs/alveo_u250.md) | the sister port this one copies: the same WG 8 slice on four DDR4 MIGs |
| [docs/bcu1525_wg.md](../../docs/bcu1525_wg.md) | the shared WG 8 design: the memory path, the clocks, the floorplan |
| [docs/targets.md](../../docs/targets.md) | the targets and their variants |

## What works today

- `opentpu.target.load("alveo-u50")`: S 1, 8 channels x 1 GiB, 128-byte beats, AW 33, 8 GiB,
  ARCH_HASH `0x945866b3`. Images compile against it offline (LFM2.5-230M 0.266 GiB, Qwen3.5-2B
  1.817 GiB).
- `make pins`: the PCIe lanes, reference clock and PERST# from the installed
  `xilinx_u50_gen3x16_xdma_5_202210_1` board file.
- `make lint`: the target tests.

## What is not here yet

- `run_vivado.sh`, `vivado/bd_wg_u50.tcl` (XDMA, the clock wizard, `hbm_memory_subsystem_v2_0`),
  the top's HBM variant and `constraints/alveo_u50_wg_floorplan.tcl` / `_wg_top.tcl`.
- Any card run: the U50 has no JTAG, so the only way in is `xbmgmt program` (persistent), and the
  recovery path has not been verified on this card. `docs/alveo_u50.md` section 7.

## Building the pins

    make pins                          # or: make pins U50_XSA=/path/to/hw.xsa

The committed `constraints/alveo_u50_wg_*.xdc` are that script's output for the installed
platform.
