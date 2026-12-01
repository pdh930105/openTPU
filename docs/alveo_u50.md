# openTPU on the Alveo U50

The Alveo U50 is an XCU50 (`xcu50-fsvh2104-2-e`) with **8 GB of HBM2** (~316 GB/s), **two SLRs**
(the HBM2 sits in SLR0), PCIe Gen3 x16 and **no DDR4 and no MIG**. This page is the port: the
card, the memory and clock plan, the resource budget, what is in the tree today, and what the
bring-up image still needs. Labels as everywhere else: **card** is measured on hardware, **xsa**
is read from AMD's platform, **estimate** is arithmetic.

Status: **target, host-side machine and pin constraints are in** (2026-12-01); **the bitstream is
not built and nothing has been run on the card.** The U50 has no JTAG port, so unlike the U250
there is no volatile way to try an image — see "Programming".

## 1. The card

| | U50 | U250 (built, for comparison) |
|---|---|---|
| part | `xcu50-fsvh2104-2-e` | `xcu250-figd2104-2L-e` |
| SLRs | **2** (HBM in SLR0) | 4 |
| memory | **8 GB HBM2**, ~316 GB/s, `hbm_memory_subsystem_v2_0` | 4 x 16 GB DDR4-2400 ECC RDIMM, 76.8 GB/s, 4 x MIG |
| PCIe | Gen3 x16 (negotiated **x4** in this host: the PCH root port `00:1c.4` is x4) | Gen3 x16 |
| JTAG | **none** | micro-USB |
| user region (xsa) | LUT 705,520 / DSP 4,920 / BRAM 1,116 / FF 1,411,040 | (full part) |

The xsa numbers are the Vitis platform's `availableResources` for the user region
(`xilinx_u50_gen3x16_xdma_5_202210_1/hw/hw.xsa`, `xsa.json`); the U50's shell occupies its own
static region, so these are what the accelerator gets.

## 2. Does the design fit? (estimate, from the 150 MHz U250 build)

| resource | U250 build | U50 user region | share |
|---|---|---|---|
| LUT (logic + distributed RAM) | 332,250 + 49,412 = 381,662 | 705,520 | **54 %** |
| DSP | 1,514 | 4,920 | **31 %** |
| BRAM36-equivalent | 513.5 | 1,116 | **46 %** |
| FF | 469,015 | 1,411,040 | **33 %** |

It fits with room for the wider channel bridge the bandwidth needs (§4). The risk is not area but
**two SLRs instead of four**: at 150 MHz the U250 build closes with WNS +0.028 ns after spreading
the slice over 4 SLRs; half the SLRs doubles the local density and halves the cross-SLR budget.
Plan: the first image at **100 MHz**, where the U250 closed with +0.006 ns and much more margin.

## 3. Memory plan

The HBM subsystem's SIs are **512-bit AXI4, 33-bit address** (the whole 8 GiB), and the IP does
the interleaving to the 32 HBM pseudo-channels internally. So the slice's 8 virtual channels are
8 address windows, not 8 controllers:

| | |
|---|---|
| channels | 8 x 1 GiB (`channels_per_slice` 8, `channel_bytes` 2^30) |
| beat | 128 B (`beat_bytes` 128, `WG` 8 x `D` 128) |
| CAW | 23 (1 GiB / 128 B) |
| AW | 33 (8 GiB) |
| host DMA | channel j at `j x 1 GiB` — the same layout as the WG targets' |
| DIMM-like ports | DIMM slot d carries channels 2d, 2d+1 in `[d x 2 GiB, (d+1) x 2 GiB)` |

`targets/alveo-u50.toml` is this machine (platform id 9, ARCH_HASH `0x945866b3`). Two images
compile against it today with no change: LFM2.5-230M 0.266 GiB and Qwen3.5-2B 1.817 GiB, both
inside 8 GiB with room for KV.

## 4. Bandwidth: what the first image can and cannot do

Port W is `WG x D = 1 KiB` a core cycle, so the accelerator asks:

| core clock | port W | U50 HBM | U250 DDR4 |
|---|---|---|---|
| 100 MHz | 102.4 GB/s | 316 GB/s | 76.8 GB/s |
| 150 MHz | 153.6 GB/s | 316 GB/s | 76.8 GB/s |

The U50's HBM is never the limit. The **bridge to it is**:

| image | channel bridge | SI count | ceiling |
|---|---|---|---|
| v1 | 256-bit `otpu_hbm_ch` (as the U250's) | 4 (one a DIMM-like port) | 4 x 64 B x 300 MHz = **76.8 GB/s** |
| v2 | 512-bit bridge | 8 (one a channel) | 8 x 64 B x 300 MHz = **153.6 GB/s** |

v1 is a bring-up image that runs at the U250's speed on the U50 (same 76.8 GB/s, same clock) and
proves PCIe, the HBM subsystem, the calibration handshake and the host stack. **v2 is the one
that uses the card**: 153.6 GB/s = 2x the U250, so decode on a resident model is ~2x after the
same DRAM efficiency (measured 59-87 % on the U250), and ~150-190 tok/s for Qwen3.5-2B int8
against the U250's 46.7 (projection, 87 -> 93 % efficiency). The bridge widening is a parameter,
not a redesign: `otpu_hbm_ch` already takes the AXI width.

## 5. Clocks

The U50 has **no general-purpose board clock**: the board file lists the 100 MHz PCIe reference
(AF9/AF8), the CMC's clock and the SFP references, nothing else. So one MMCM on the PCIe
reference drives everything, as the U250's clock wizard does from its 300 MHz board clock:

| clock | source | use |
|---|---|---|
| `pcie_refclk` | AF9/AF8, 100 MHz | the MMCM's input; also the HBM subsystem's `HBM_REF_CLK` (xsa: 100 MHz) |
| `core_clk` | MMCM VCO 1200 / 12 (100 MHz) | control side, governor |
| `acc_clk2x` | VCO / 6 (200 MHz) | the top's BUFGCE_DIV pair -> `acc_clk` 100 MHz |
| `aclk` | VCO / 4 (300 MHz) | the channel bridges, the HBM SIs, the DMA |
| `xdma_aclk` | 250 MHz | XDMA |
| `hbm_aclk` | **output** of the HBM subsystem, 450 MHz (xsa) | unused by v1, telemetry only |

150 MHz core is VCO / 8, so the same MMCM with a different divide (the U250's `CORE_KHZ` knob).

## 6. What the bitstream still needs

1. **A block design** `bd_wg_u50.tcl`: XDMA Gen3 x16 (the U250's settings), the clock wizard
   above, `hbm:1.0` (the plain HBM IP, below), a SmartConnect onto its 32 pseudo-channel ports,
   the reset tree, the SYSMON and the control interconnect. The platform's XSA is the reference
   for the memory parameters (8 GB, hbm_aclk 450 MHz, HBM_REF_CLK 100 MHz, ECC on) — it is on
   this host.
   - **Which HBM IP (probed on this host, 2026-12-01):** `hbm_memory_subsystem:2.0` — the one the
     Vitis platform uses (`ulp_hmss_0_0`) — is an RDI IP: `create_ip` exposes no parameters and a
     block design refuses the cell ("Found unsupported IP") even with the card's board part
     installed (`xilinx.com:au50:part0:1.1`, which is not in this host's `get_board_parts`; it can
     be added as a board repository from the XSA's `board/1.1/`). **`hbm:1.0` is the one to use:**
     a plain IP, instantiable, whose `SUPPORTED_PARTS` include `xcu50-fsvh2104-2-e`, with 32 AXI4
     slave ports (`AXI_00` .. `AXI_31`, one a pseudo-channel of the 8 GB), an APB configuration
     port and the user clocks. The design is the standard HBM shape: `hbm_0` + a SmartConnect that
     routes the eight channel windows (and the host's DMA) onto the 32 pseudo-channels.
   - The top's four `S_AXI_P<d>` (512-bit, 4 ID bits, aclk) are the memory hand-off: v1 connects
     them to the SmartConnect, so **the U250 top is reused unchanged** once its DDR4 pins are
     compiled out (`OTPU_WG_HBM`, a new define: no `ddr4_*` ports, no MIG reset/calib ports).
   - The HBM subsystem's calibration replaces the MIG's: `calib<d>` becomes the subsystem's
     `calibration_done`, and `mig_rst<d>` its `hbm_aresetn`.
2. **The top's HBM variant** `otpu_fpga_top_bcu_wg` + `OTPU_WG_HBM` (v1) and, for v2, per-channel
   `S_AXI_P<d>` with the pair/hmux replaced by a per-channel host arbiter.
3. **A 2-SLR floorplan** `alveo_u50_wg_floorplan.tcl`. The platform's own pblocks are the
   starting point (xsa `tcl_hooks/impl.xdc`): SLR0 `CLOCKREGION_X0Y0:X5Y3` + `SLICE_X206Y0:X232Y29`
   + `DSP48E2_X30Y0:X31Y5` + `RAMB18_X12Y0`.., SLR1 `CLOCKREGION_X0Y4:X5Y7` + X6Y7. The slice goes
   in SLR1 (away from the HBM's AXI interfaces in SLR0), the bridges and the DMA in SLR0 beside
   them.
4. **Programming** — see below.

## 7. Programming (not attempted)

The U50 has **no JTAG port and no flashless boot**: a full image (our own PCIe + HBM subsystem)
is the card's base image and goes in with `xbmgmt program` over PCIe, persistently. That is
recoverable only while a management function enumerates; if the image's PCIe does not come up, the
card needs the platform's recovery path (in the U50's case, the golden image / recovery jumper —
**not yet verified on this card**). This is why the U250 was brought up over JTAG first.

Consequences for the port:

- every step up to a built `.bit` is safe and is what this branch does;
- the first card run needs an explicit decision plus a verified recovery path (the stock shell's
  BDF and `xbmgmt` output are recorded in `docs/alveo_u250.md` §"The U50");
- until then the machine can be exercised on the **ISA simulator** (`opentpu.isasim` with the U50
  target's Config) and on the U250 with the same slice, which is what the target's tests do.

## 8. The host and the driver

The image would enumerate as its own PCIe endpoint (`10ee:7028`, as the U250's does) and the host
stack would use `/dev/xdma1` (the U250 is `xdma0`), `otpu-setup --rescan` picking it up. The
channel map the driver needs is the one in §3: 8 channels, 1 GiB each, 128-byte beats — the same
`channel_map` shape as the U250's, so no driver change beyond the device name.

## 9. Build (planned)

    make -C boards/alveo-u50 pins     # regenerate the two XDC from the platform's board file
    make -C boards/alveo-u50 bd       # the block design only (minutes)
    make -C boards/alveo-u50 synth    # 100 MHz, JOBS 2, SYNTH_THREADS 4
    make -C boards/alveo-u50 impl

The Makefile and `run_vivado.sh` land with the block design; `scripts/gen_pins.py` and the XDC it
generated are here now.
