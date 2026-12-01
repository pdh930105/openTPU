# openTPU on the Alveo U250

The Alveo U250 is a VU13P (`xcu250-figd2104-2L-e`) with four 16 GB DDR4-2400 ECC RDIMMs, PCIe
Gen3 x16 and four SLRs. This directory builds openTPU for it: the BCU1525's WG 8 design, one
slice of 8 channels, on AMD's DDR4 MIG, with this card's pins, floorplan and top constraints. The
reference pages:

| | |
|---|---|
| [docs/alveo_u250.md](../../docs/alveo_u250.md) | the card, the target, what differs from the BCU1525's WG build, the build and programming |
| [docs/bcu1525_wg.md](../../docs/bcu1525_wg.md) | the shared WG 8 design: the memory path, the clocks, the floorplan |
| [docs/lfm2.md](../../docs/lfm2.md) | LFM2: the host stack, the commands, the accuracy |
| [docs/host.md](../../docs/host.md) | the XDMA driver and the host |
| [docs/targets.md](../../docs/targets.md) | the targets and their variants |

## What you need

- **Vivado with a license for the VU13P.** `run_vivado.sh`'s preflight checks the part and stops
  with what is missing (about a minute). The build host needs 32 GB of RAM or more.
- **The Vitis U250 platform** for `make pins`: `scripts/gen_pins.py` reads the board file from
  `xilinx_u250_gen3x16_xdma_4_1_202210_1/hw/hw.xsa` (or `U250_XSA`). The committed
  `constraints/alveo_u250_wg_*.xdc` are that file's output.
- **The card's four RDIMMs** (`MTA18ASF2G72PZ-2G3` or the same 2Gx72 part): the MIG's part, 72
  data bits, ECC, one rank. All four slots populated; the accelerator runs only with every DIMM
  calibrated.
- **Cooling and a host with the XDMA driver** (`sudo otpu-setup`), as the BCU1525's
  ([docs/host.md](../../docs/host.md)).

## Building

    make lint       # offline: the target and build tests, the U250 top lint (Verilator)
    make pins       # regenerate constraints/alveo_u250_wg_{pins,clocks}.xdc
    make bd         # the block design only (minutes): the MIGs, XDMA, clocks, checks
    make synth      # synthesis -> build/vivado_alveo_u250_wg
    make impl       # the implementation of that synthesis, then otpu.bit and otpu.mcs
    make bit        # both in one call

The defaults are the low-load development build: `CORE_MHZ=100`, `JOBS=2`, `SYNTH_THREADS=4`,
Vivado's default strategies. `OUT_DIR` is the build directory. The header of `run_vivado.sh` has
every knob (`WG_SLR`, `WG_SET`, `WG_FP`, `WG_MMCM`, `WG_MXU_COLS0`, `WG_STOP`, `FAST`, ...).

## Programming

The image owns PCIe and the MIGs, so it is the card's base image, not an XRT user image. Two
ways in, and the first is the one to bring up with:

    make jtag                         # over the micro-USB JTAG port: volatile, the flash untouched
    sudo otpu-setup --rescan          # the 10ee:7028 endpoint enumerates
    make jtag JTAG_ARGS=--boot        # JPROGRAM: the flash's image back (or just power-cycle)

    make program                      # sudo xbmgmt program -d 0000:01:00.0 --image .../otpu.mcs -b SHELL

`make program` writes the MCS at `0x01002000`, behind the write-protected golden image; it is
compressed (61 MB) and built for the flash's 32-bit SPI addresses. That is persistent, and
`xbmgmt program --revert-to-golden` needs a management function to enumerate, which openTPU's
single-PF image does not have, so keep the shell's `partition.mcs` and the JTAG cable at hand
before flashing. Power-cycle the card afterwards. Either way `otpu-setup` then binds the openTPU
XDMA driver, and

    make selftest                     # otpu-selftest against the card, /dev/xdma0
    make bringup BRINGUP_ARGS="--hold 40"    # RESUME, GO, the DIMMs, the memory test, self-test

runs the host's self-test under `sudo -E` (the card's register file is root-only); `make bringup`
runs the whole bring-up under a governor guard and leaves the card RUN for the model run of
[docs/alveo_u250.md](../../docs/alveo_u250.md) section 6. Add `--serial S --part 'xcu250*'
--board alveo-u250` to `BRINGUP_ARGS` (and drop `--no-jtag`) to program over JTAG first. Section 5
has the details.
