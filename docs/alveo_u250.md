# The Alveo U250: WG 8 on four ECC RDIMMs

The Alveo U250 (`xcu250-figd2104-2L-e`, a VU13P) is AMD's bigger UltraScale+ PCIe card: four SLRs,
four DDR4 DIMM slots, PCIe Gen3 x16 and no LEDs, USB UART or board management controller in the
board file. This page is the U250's target and build: what the card is, what the target says, how
the image differs from the BCU1525's WG 8 one ([bcu1525_wg.md](bcu1525_wg.md)), how to build and
program it, and how to run a model on it ([lfm2.md](lfm2.md)). The flow itself is the BCU1525's:
the same RTL, block design and scripts (`boards/bcu1525/vivado/`), with the U250's pins,
floorplan and top constraints; the wrapper is `boards/alveo-u250/`.

## 1. The card

| | |
|---|---|
| Part | `xcu250-figd2104-2L-e` (VU13P), four SLRs, 400K LUTs an SLR |
| Memory | 4 x 16 GB DDR4-2400 x4 ECC RDIMM, Micron `MTA18ASF2G72PZ-2G3`, one a DIMM |
| Memory pins | 72 data bits, 18 strobe pairs, `par`; no DM (the MIG's `DataMask NONE`) |
| Clock | 300 MHz differential to each DIMM (`clk300_0 .. 3`) |
| Host | PCIe Gen3 x16, XDMA; refclk `AM11/AM10`, PERST# `BD21` |
| GTY | quads 224-227 (XDMA's `select_quad 227`, the BCU1525's) |

The U250 and the VCU1525 (the BCU1525's card) are pin compatible where it counts: all 576 DDR4
balls, the four 300 MHz clock pairs, the PCIe reference clock and lanes, and PERST# are at the
same sites. `scripts/gen_pins.py` reads AMD's U250 board file from the installed Vitis platform
(`xilinx_u250_gen3x16_xdma_4_1_202210_1/hw/hw.xsa`, `board/board_files/part0_pins.xml`) and writes
`constraints/alveo_u250_wg_pins.xdc` (651 ports: 4 x 144 DIMM, 64 PCIe, 8 clocks, the
reference clock pair, PERST#) and `constraints/alveo_u250_wg_clocks.xdc`.

What is not on the card, and so not in the image: LEDs, the USB UART, the I2C/BMC UART. Its
target sets `OTPU_WG_NOBMC` (make_wg.py), the top leaves those ports out, and the governor
answers its identity in SAFE (`GOV_REG` 0).

## 2. The target

`targets/alveo-u250.toml`, `platform_id` 8, `board = "alveo-u250"`:

| | |
|---|---|
| Slices | 1 (`S = 1`), WG 8 (8 physical MXU columns, 8 weight rows a step) |
| Channels | 8 virtual, 2 a DIMM (channels `2d` and `2d + 1` on DIMM `d`), 8 GiB each |
| Card memory | 64 GiB (`channel_bytes` 8 GiB, CAW 26), `AW` 36 |
| MIG | one 512-bit AXI4 port a DIMM, 300 MHz, AXI address 34 bits |
| DIMM map | C0 SLR0, C1 SLR1, C2 SLR2, C3 SLR3 (one a die) |
| Core | 100 MHz development image, 150 MHz image built (`_150`, WNS +0.028 ns); 120/150 are an even divide of the 1200 MHz VCO |

The address space is the BCU1525 WG one with the DIMMs' size doubled: a virtual channel is 8 GiB,
the host's DMA reaches channel `j` at `j x 8 GiB`, and the top interleaves it into the DIMM's 16
GiB (`{off[32:12], j & 1, off[11:0]}`). The variants are the BCU1525's (`:kt`, `:bhw`, `:bhw16`,
`:ic`, `:wmx`): they are about the DIMMs' banks and the ISA, not the card.

## 3. What differs from the BCU1525's WG build

The RTL, the block design and the scripts are shared (`boards/bcu1525/vivado/bd_wg.tcl`,
`create_project_wg.tcl`, `build.tcl`); `make_wg.py` writes the board into `wg_params.tcl`:

| `wg_params.tcl` | BCU1525 | Alveo U250 |
|---|---|---|
| `WG_PART` | `xcvu9p-fsgd2104-2L-e` | `xcu250-figd2104-2L-e` |
| `WG_CONS` / `WG_XDC` | `boards/bcu1525/constraints` / `bcu1525` | `boards/alveo-u250/constraints` / `alveo_u250` |
| `WG_MAW` | 33 (8 GB a DIMM) | 34 (16 GB a DIMM) |
| `WG_MEM_TYPE` / `WG_MEM_PART` | `UDIMMs` / `MTA8ATF1G64AZ-2G3` | `RDIMMs` / `MTA18ASF2G72PZ-2G3` |
| `WG_DATA_W` / `WG_DM` / `WG_ECC` | 64 / `DM_NO_DBI` / false | 72 / `NONE` / true |
| `WG_MCS_ADDR` (flash) | `0x0` | `0x01002000`, behind the golden |
| `OTPU_WG_ECC`, `OTPU_WG_NOBMC`, `OTPU_WG_SLRS` | -- / -- / 3 | defined / defined / 4 |

The ECC DIMMs are the interesting part of the RTL change. The MIG drives one rank (one clock pair,
CKE, chip select and ODT), 72 data bits and 18 strobe pairs, and `par`; there are no DM pins. The
top's `OTPU_WG_ECC` ports are the card's full 144 balls a DIMM, and the top ties the second clock
pair, the second CKE and ODT, and chip selects 3:1 off (`OTPU_WG_IDLE`). With ECC the MIG also
exposes an AXI4-Lite control/status port (`C0_DDR4_S_AXI_CTRL`: the ECC error counters and the
scrub's), which the block design connects through an AXI4-Lite clock converter to `sc_ctl`'s
`M04 .. M07`; the host finds it in BAR0 at `0x40000 + d x 0x10000` (the old LiteDRAM CSRs' place).
Without ECC (the BCU1525) all of that is absent.

`OTPU_WG_SLRS` 4 gives the top one DCIRESET in each SLR (a VU9P takes three). The pin file
constrains the four DIMMs, PCIe, the clocks and PERST#; the floorplan
(`alveo_u250_wg_floorplan.tcl`) puts `u_sys/u_board` and the eight bridge core halves in one SLR
(make_wg.py `--slr`, default 2): the U250's floorplan is one pblock, not the BCU1525's two-slice
`s2` one, and the two-slice options (`--plan`) do not apply.

## 4. Building

    make bd         # the block design only: the MIGs, XDMA, clocks, validate_bd_design, checks
    make synth      # synthesis and its reports
    make impl       # the implementation of a finished synthesis, then otpu.bit and otpu.mcs
    make bit        # both in one call

The defaults are a low-load development build: `CORE_MHZ=100`, `JOBS=2` (at most two runs at
once), `SYNTH_THREADS=4`, Vivado's default strategies. `OUT_DIR` defaults to
`build/vivado_alveo_u250_wg`. The knobs of `run_vivado.sh` (its header has all of them):
`WG_SLR` (0-3), `RLY`, `WG_SET`, `WG_FP`, `WG_MMCM`, `WG_MXU_COLS0`, `WG_HRS`, `WG_PRS`,
`WG_STOP=synth|link`, `PCIE_LANES`, `FAST`, `PREFLIGHT`, `BUILD_ID`, `VIVADO`, `PYTHON`. Its
preflight checks the part and its license before anything is generated (the VU13P is outside the
free tier; `PREFLIGHT=0` skips it).

**Check `reports/SUMMARY.txt` before loading.** The implementation writes `otpu.bit` either way,
but a negative WNS or WHS is a build to fix, not an image to run. The bitstream is configurable
for the U250's flash: master SPI x4 with 4-byte addresses (`SPI_32BIT_ADDR`, the stock shell's
`BSPI` = `0x66C`), a falling-edge capture clock and compressed (the 61 MB image has to fit the
112 MB above the golden). Those settings are in the generated pins XDC (`gen_pins.py`).

The first build at 100 MHz (2026-11-30) closes: **WNS +0.022 ns, WHS +0.009 ns** for the
`core_clk_otpu_bdw_clk_wiz_0_0` (10 ns) domain, the slowest clock `acc_clk` at 112.9 MHz fmax;
`otpu.bit` is 61,098,856 B (`BSPI` `0x66C`, `COR0` `0x384235e5` against the stock shell's
`0x38423fe5`: two COR0 bits the stock image sets and this one does not, neither used in SPI x4
boot), and `otpu.mcs` starts at `0x01002000` with its sync word at `0x01002050`. `report_power`
(vectorless, low confidence) estimates 22.7 W on-chip, 36.9 C junction.

## 5. Programming

A full bitstream owns PCIe and the MIGs, so it cannot be an XRT *user* image: `xbmgmt program
--user` expects a shell with an XDMA endpoint. The image goes into the card's base image instead.
The U250's flash keeps the Xilinx golden image write-protected at `0x0`, so `make impl` writes the
MCS at `0x01002000` (`WG_MCS_ADDR`; the BCU1525's is `0x0`), which is also XRT's bitstream-guard
address (`dftBitstreamGuardAddress`). The MCS starts with `0x50` `FF` bytes and its sync word at
`0x01002050`, the same layout as the installed platform's `partition.mcs`.

While the stock Xilinx shell runs, its management function is `01:00.0` (the user function is
`01:00.1`); program through the management one:

    sudo xbmgmt program -d 0000:01:00.0 --image build/vivado_alveo_u250_wg/otpu.mcs -b SHELL

Then power-cycle the host/card (the image loads at PCIe reset) and check `lspci -d 10ee:` for the
openTPU endpoint (`10ee:7028`, function 0). That is persistent: the card boots openTPU's image
until the Xilinx shell is put back. `xbmgmt program --revert-to-golden` needs a management
function to enumerate, which openTPU's image does not have (it is a single-PF endpoint), so
flashing it over PCIe is one-way on this host: keep a copy of the shell's `partition.mcs` and a
JTAG recovery path at hand. Flash only after that path is at hand.

Before flashing, load the same image over the micro-USB JTAG port instead: it is volatile, so the
flash (and the golden's recovery image) stay untouched, and a power cycle or `JPROGRAM` puts the
Xilinx shell back:

    make jtag                        # scripts/load_jtag.py: program otpu.bit over the micro-USB port
    sudo otpu-setup --rescan         # the new endpoint (10ee:7028) enumerates
    make jtag JTAG_ARGS=--boot       # JPROGRAM: boot the flash's image (the way out)

![Where the micro-USB JTAG cable goes on the U250](images/u250_jtag_port.png)

The connector is on the front bracket at the **bottom**: AMD lists what is visible through the
bracket top to bottom as the triple status LEDs, QSFP0 (port 1, upper), QSFP1 (port 2, lower) and
the USB (UG1289, "QSFP28 Module Connectors"), so the port is below QSFP1 and closest to the PCIe
card-edge fingers. On an active-cooling card it sits behind the shroud, which is why the cable
needs a slim shell and a long exposed connector; the passive cards reach it directly.

The port is the micro-USB connector's FT4232HQ (it enumerates as Xilinx, `0403:6011`; covered by
`opentpu/host/pcie/60-otpu.rules`). Vivado's hardware manager sees the device as `xcu250_0`
(PART `xcu250`, the Alveo name for the VU13P); `OTPU_JTAG_SERIAL` (or `--serial`) picks the target when more than one
cable is attached. This is AMD's own custom-RTL flow for the card (UG1289): the micro-USB port is
the "USB-JTAG configuration port", and JTAG configuration is allowed at any time regardless of the
mode pins. The implementation's compression matters here too: the 61 MB image is minutes over
JTAG, not the 113 MB uncompressed one.

The image has openTPU's own XDMA endpoint (device id 0x7028, BAR0 1 MB, the same as the BCU1525's
WG build), so `otpu-setup` binds the openTPU XDMA driver and `/dev/xdma0_*` appears
([host.md](host.md)). The registers answer only after the PCIe link trains; the card's `PERST#` is
the host's slot reset.

## 6. Running a model

The host stack is board-agnostic (`opentpu/host/board.py`, `cards.py`): the U250's image has the
same BAR layout and DMA windows as the BCU1525's, so the LFM2 flow of [lfm2.md](lfm2.md) runs
unchanged:

    OTPU_TARGET=alveo-u250 otpu-selftest --sim --model lfm2    # the ISA simulator, before the card
    sudo otpu-chat --model lfm2 --backend board                # on the card

The card's registers are on `xdma0_control`, which the udev rules keep root-only (it programs the
DMA engines), so the host commands that touch the card run under `sudo`; `make selftest` and
`make bringup` do. The card's identifier (platform id 8) is in the image's governor words
(`PLATFORM`, `ARCH_HASH`, `BUILD_ID`): a program compiled for another target is refused, and
`opentpu.target` must be told `alveo-u250` (or `OTPU_TARGET=alveo-u250`) when compiling off the
card.

Measured on the card (2026-12-01, the first image of section 7; LFM2.5-230M's int8 image at a
2048-token KV): decode **251 tok/s** (device; 0.40 Mcycles a token at 100 MHz), prefill ~430
tok/s (device) and a 0.1 s TTFT once the image is cached. `otpu-selftest --model lfm2` (its model stage: the card against the ISA
simulator with the bitstream's own configuration) gives the same tokens token for token.
[`Alveo_test.md`](../Alveo_test.md) has the full table: eleven model/format rows (five models:
LFM2.5-230M, Qwen3-0.6B, Qwen3.5-0.8B, LFM2-2.6B, Qwen3.5-2B) at 100 MHz and 150 MHz, with the
effective DRAM bandwidth and the comparison against the production card's `README.md` numbers.
It also carries the bottleneck analysis (decode is DRAM-bound at M = 1, prefill is MXU-bound at
M = 4-8) and a ranked list of the next studies: speculative decode on the card, models resident
in the 64 GiB, DRAM efficiency, small-model prefill bubbles, format Pareto, context scaling.

## 7. State

The block design validates and the 100 MHz development image is built and closed: WNS +0.006 ns,
WHS +0.009 ns, `otpu.bit` 61,130,499 B with the stock shell's `BSPI` (`0x66C`), `otpu.mcs` at
`0x01002000` (sync at `0x01002050`, 61 MB, inside the 112 MB above the golden).

The first image (the one before the memory-segment fix below, WNS +0.022 ns) was brought up over
the micro-USB JTAG on 2026-12-01, volatile: `make jtag` programs the image,
`sudo opentpu/host/setup_pcie.sh --rescan` enumerates `10ee:7028`, and

    make bringup BRINGUP_ARGS="--hold 40"

takes the governor through RESUME and the GOs to RUN with the four DIMMs on (`ID` `0x4f545055`,
die ~45 C; `--no-bmc` is in the target's defaults, the board file has no BMC). The U50 in the same
host (`0000:05:00.0`, `10ee:5020/5021`) is never touched: the rescan only removes the shell's
functions on the port it recorded for the U250. Its own port is `docs/alveo_u50.md` (the HBM
card: `targets/alveo-u50.toml`, `boards/alveo-u50` and the 100 MHz bitstream — the machine, the
block design, the 2-SLR constraints and a built 100 MHz image (DRC clean, WNS +0.002 ns; no flash
image); the card has no JTAG, so nothing there is written to it).

The host's root port left its non-prefetchable memory window disabled while programming the card's
BARs above it, which turned every MMIO access into a UR (`0xffffffff`, `DevSta` UnsupReq) although
the endpoint enumerated. `relink.sh`'s `fix_bridge_window` widens the window to the card's BARs
(`0x40900000-0x40afffff` here) on every rescan.

One memory-map bug turned up in the first image. `bd_wg.tcl` assigned the MIG's memory segment
with a literal `8G` (the BCU1525's DIMM), so the MIG decoded only the lower half of each 8 GiB
channel: host reads and writes past channel byte 4 GiB hung, which is what the self-test's `addr`
stage and `otpu-diag --only mem` reported. The segment is `DIMM_GIB` now (16 GiB at WG_CAW 26, all
of each 16 GB DIMM): `make bit` produces the image above with it.

The new image was loaded over JTAG on 2026-12-01 (volatile, `DONE` per SLR `1 1 1 1`) and its
memory map is verified on the card: the scrub passes, a tag at 0 and 4 GiB of all eight channels
reads back its own value, and the whole walk shows no aliasing. The 16 GB DIMMs' upper halves are
live. Section 6's chat numbers are from the first image; the model tables of `Alveo_test.md` are
from the new one.

A 150 MHz image is built and has run: `build/vivado_alveo_u250_wg_150`, `CORE_MHZ=150`, WNS
+0.028 ns / WHS +0.009 ns, `otpu.bit` 60,405,723 B (`otpu.mcs` at `0x01002000`). `core_clk` closes
at 187.3 MHz; `acc_clk` is the tight one at 153.1 MHz (slack 0.134 ns), so 160 MHz and above need
work on that domain. On the card, decode moves 1.01-1.02x on the 2B models (DRAM-bound) and
1.04-1.18x on the small ones, while prefill moves 1.42-1.50x: LFM2.5-230M int8 244 / 654 tok/s,
Qwen3.5-2B int8 33.1 / 94.6, LFM2-2.6B int8 25.7 / 58.3 (decode / prefill, device).

The flash still holds the Xilinx shell: the bring-up is the volatile JTAG path, which leaves the
flash and the golden untouched. With the full memory map verified, `make program` (the MCS at
`0x01002000`) is the persistent option; `make jtag JTAG_ARGS=--boot` or a power cycle returns the
shell's image.

## 8. What this branch adds

| Area | Change |
|---|---|
| Target | `alveo-u250` (platform id 8): one slice at WG 8, 8 virtual channels (2 a DIMM), 8 GiB a channel, 64 GiB, `AW` 36, CAW 26, `WG_MAW` 34 — `targets/alveo-u250.toml`, `opentpu/target.py` |
| Board | the card's pins, floorplan and top constraints from AMD's U250 board file; the JTAG loader (`load_jtag.py`), the `Makefile` and the README — `boards/alveo-u250/` |
| Shared WG flow | a board table (part, MIG part/type/width, flash address, SLR map, BMC) in `make_wg.py`; `WG_MAW` threads the MIG's AXI width through `bd_wg.tcl`; `DIMM_GIB` memory segments; the ECC MIGs' control/status registers at BAR0 `0x40000 + d*0x10000`; the MCS at `WG_MCS_ADDR` (`post_impl.tcl` never falls back to `0` on the U250, where the golden sits) |
| RTL top | `OTPU_WG_ECC` (72 data bits, 18 strobes, `par`, one rank driven, the rest idle) and `OTPU_WG_NOBMC` (no LED, UART or BMC UART), `OTPU_WG_SLRS` (four DCIRESETs on the VU13P) — `rtl/boards/bcu1525/otpu_fpga_top_bcu_wg.sv` |
| Vivado 2022.1 | the block design re-fetched for `create_ip_run`, `foreach` instead of `lmap` (2022.1 has none), the BD wrapper's `mig_rst[d]` pin name — `build.tcl`, `make_wg.py`-driven files, `bcu1525_wg_top.tcl` |
| Host | `relink.sh`: the root port's non-prefetchable window and a stock shell's functions on rescan; the U200/U250/U280/U55C USB-JTAG (`0403:6011`) in the udev rules and `setup_pcie.sh`; `.mcs` in SPIx4 order in `bpi_image.py` |
| Bring-up | `wg_bringup.py --part/--board` (JTAG target by the Alveo's `xcu250*` name), `--no-bmc` and its governor-die fallback; `JtagAxi` opens by part pattern — `wg_bringup.py`, `jtagaxi.py`, `jtagaxi.tcl` |
| Tests | `test_bcuwg_build.py` (the board table, the U250 build and constraints), `test_target.py`, `test_wg_bringup.py`, `test_jtagaxi.py`, `test_setup_pcie.py`, `test_bpi_image.py` |

