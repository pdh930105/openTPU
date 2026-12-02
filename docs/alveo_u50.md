# openTPU on the Alveo U50

The Alveo U50 is an XCU50 (`xcu50-fsvh2104-2-e`) with **8 GB of HBM2** (~316 GB/s), **two SLRs**
(the HBM2 sits in SLR0), PCIe Gen3 x16 and **no DDR4 and no MIG**. This page is the port: the
card, the memory and clock plan, the resource budget, what is in the tree today, and what the
bring-up image still needs. Labels as everywhere else: **card** is measured on hardware, **xsa**
is read from AMD's platform, **estimate** is arithmetic.

Status: **the machine, the host-side stack, the block design, the 2-SLR constraints and the 100 MHz
image are in** (synthesis 52 % of the part; routed with DRC 0 and WNS +0.002 ns, 2026-12-02), and
**nothing has been run on the card**. The U50 has no JTAG port, so unlike the U250 there is no
volatile way to try an image — see "Programming".

## 1. The card

| | U50 | U250 (built, for comparison) |
|---|---|---|
| part | `xcu50-fsvh2104-2-e` | `xcu250-figd2104-2L-e` |
| SLRs | **2** (HBM in SLR0) | 4 |
| memory | **8 GB HBM2**, ~316 GB/s, `hbm:1.0` (not the RDI `hbm_memory_subsystem`) | 4 x 16 GB DDR4-2400 ECC RDIMM, 76.8 GB/s, 4 x MIG |
| PCIe | Gen3 x16 (negotiated **x4** in this host: the PCH root port `00:1c.4` is x4) | Gen3 x16 |
| JTAG | **none** | micro-USB |
| full part | LUT 871,680 / FF 1,743,360 / DSP 5,952 / BRAM 1,344 / URAM 640 | (full part) |
| Vitis user region (xsa) | LUT 705,520 / FF 1,411,040 / DSP 4,920 / BRAM 1,116 / URAM 544 | — |

The xsa numbers are the Vitis platform's `availableResources` for its user region (the shell
occupies the rest). This port is **not** that shell: it is a full custom bitstream (our own XDMA
and HBM IP), so it owns the **full part**, and the user-region column is only the reference the
first estimate used.

## 2. Does the design fit? (measured: 100 MHz synthesis, 2026-12-02)

Both images (100 MHz, `OTPU_WG_HBM`, no hmux) synthesize to (v1 = four 512-bit AXI4 pairs and
256-bit bridges; v2 = eight 512-bit AXI3 channel ports and `NAT_XQB 1`):

| resource | v1 | v2 | full part | v2 share | (xsa user region) |
|---|---|---|---|---|---|
| LUT (logic + LUTRAM + SRL) | 452,430 | 494,732 | 871,680 | **57 %** | (70 %) |
| FF | 566,540 | 638,365 | 1,743,360 | **37 %** | (45 %) |
| DSP | 1,504 | 1,504 | 5,952 | **25 %** | (31 %) |
| BRAM36-equivalent (394 x 36 + 45 x 18) | 416.5 | 416.5 | 1,344 | **31 %** | (37 %) |
| URAM | 156 | 156 | 640 | **24 %** | (29 %) |

Where v2 is: `u_sys` (the slice) 217,460 LUTs, 279,011 FF, 310 RAMB36 + 41 RAMB18, 156 URAM,
1,504 DSP (v1: 219,311 / 243,390 — the wider posted path's FF, the wider bridges' LUTs are a wash);
`u_bd` (XDMA, the HBM IP and the **four per-port SmartConnects**) 275,272 LUTs, 358,349 FF, 84
RAMB36 + 4 RAMB18 (v1: 231,122 / 322,145). Each `sc_p<d>` grows from 37,826 to 48,856 LUTs: the
port's second 512-bit AXI3 slave, its 64-byte-beat FIFOs and the wider arbitration. The
SmartConnects are the HBM path's extra cost against the U250's MIG + `otpu_mig_hmux`; v2 pays
about 11k LUTs a port more for the doubled channel rate.

The risk is not area but **two SLRs instead of four**: the slice's 217,460 LUTs go in SLR1 (about
half of that SLR's ~436k), `u_bd` in SLR0. Synthesis does not assign SLRs (`report_utilization
-slr` reads 0 before placement); the floorplan (§6) does, and implementation decides. The 100 MHz
image does close (WNS +0.002 ns, §6.4), but with essentially no margin, in the 300 MHz `aclk`
SmartConnect rather than in the slice. The synthesis timing (WNS +0.550 ns; the -0.823 ns hold is
the usual unplaced estimate) is not a closure claim. Plan: the first image at **100 MHz**.

**150 MHz is not a clock change on this image.** The routed 100 MHz slacks at the 150 MHz periods
(same MMCM, 1200 MHz VCO / 8; an estimate: the same paths, placement will move) read: `acc_clk`
+1.083 at 10 ns -> **-2.25 at 6.667** (fails), `acc_clk2x` +1.645 at 5 ns -> -0.02 at 3.333
(borderline), `core_clk` +4.264 -> +0.93 (thin). `aclk` stays 300 MHz and its +0.002 does not move.
The failing `acc_clk` path is the VPU's, `u_vpu/g_comp` `lp_m_reg[cls][2]` -> `wbuf`'s RAMD32:
8.610 ns of data, **7.785 ns (90 %) of it routing**, across X31 -> X65 with fan-out-294/125 nets.
The same RTL closes 150 MHz on the U250 (`acc_clk` +0.322 at 6.664), so the gap is the U50's 2-SLR
placement (SLR1 at 76 % CLB sites), not the RTL: v2's 150 MHz needs the VPU's pblock/columns (or
those nets pipelined) before the clock. Both images stay at 100 MHz: v1's 256-bit bridge would only
stall (§4), and v2's 512-bit one is synthesized and simulated at 100 MHz, where the native side caps it at
102.4 GB/s anyway.

## 3. Memory plan

The HBM IP (`hbm:1.0`) exposes **32 pseudo-channels, 256 MiB each, on AXI3 256-bit slave ports**
(`SAXI_00` .. `SAXI_31`) at fixed global addresses. The block design groups them 8 a port behind one
SmartConnect (`sc_p<d>`), and the top maps the slice's channels and the host's DMA onto that:

| | |
|---|---|
| channels | 8 x 1 GiB (`channels_per_slice` 8, `channel_bytes` 2^30) |
| beat | 128 B (`beat_bytes` 128, `WG` 8 x `D` 128) |
| CAW | 23 (1 GiB / 128 B) |
| AW | 33 (8 GiB) |
| host DMA | channel j at `j x 1 GiB` — the same layout as the WG targets' |
| port group | port d has channels 2d, 2d+1 in `[d x 2 GiB, (d+1) x 2 GiB)` |
| pseudo-channels | port d: `8d .. 8d+7`, 256 MiB each at `d x 2 GiB + k x 256 MiB` |
| a channel's | 4 pseudo-channels, `4j .. 4j+3`, all in one stack's 4 GiB |

The v2 bridge is **one 512-bit AXI3 port a channel** (`otpu_hbm_ch` ABW 512, 64-byte beats, no IDs);
each channel's port is its own slave on `sc_p<d>` (`S_AXI_P<d>_<c>`, S00/S01), beside the host's DMA
(S02). A port group's two channel slaves and its 8 pseudo-channel MIs share the SmartConnect, which does
the 512 -> 256 width conversion; the host's slave is the one on `xdma_aclk`, so that path also
crosses (the two channel slaves are already on `aclk`).

Address: the bridge emits the channel's global address itself (`otpu_hbm_ac`'s ROT map), byte `o`
of channel `j` at

```
{j, o[29], o[12], o[28:13], o[11:0]}
```

so the 4-pseudo-channel selector is `{o[29], o[12]}` (the port-group segment's bits 29:28), the
4 KiB page offset `o[11:0]` stays in place, and the page index `o[28:13]` sits above it. A channel
is therefore striped over its 4 pseudo-channels, **4 KiB a page**, all in one stack: the bridge's
read window (ARD 32 native beats = 4 KiB, and the posted writes in flight) keeps all four MIs fed.
The host's DMA takes the same permutation (the top's `remap_v2`), so it reaches channel j at
`j x 1 GiB` and sees the same layout the accelerator does. A burst (<= 512 B) is whole inside a
4 KiB page and inside one pseudo-channel.

`targets/alveo-u50.toml` is this machine (platform id 9, ARCH_HASH `0x945866b3`). Two images
compile against it today with no change: LFM2.5-230M 0.266 GiB and Qwen3.5-2B 1.817 GiB, both
inside 8 GiB with room for KV.

## 4. Bandwidth: the two images

Port W is `WG x D = 1 KiB` a core cycle, so the accelerator asks:

| core clock | port W | U50 HBM | U250 DDR4 |
|---|---|---|---|
| 100 MHz | 102.4 GB/s | 316 GB/s | 76.8 GB/s |
| 150 MHz | 153.6 GB/s | 316 GB/s | 76.8 GB/s |

The U50's HBM is never the limit. The **bridge to it** is:

| image | channel bridge | AXI side |
|---|---|---|
| v1 | 2 x 256-bit `otpu_hbm_ch` a port (the U250's), 4 ports, 4 x 512-bit AXI4 SIs | 4 x 2 x 32 B x 300 MHz = **76.8 GB/s** |
| v2 | 1 x 512-bit `otpu_hbm_ch` a channel, 8 channels, 8 x 512-bit AXI3 SIs | 8 x 64 B x 300 MHz = **153.6 GB/s** |

v1 proved the platform: PCIe, the HBM IP, the initialization handshake and the host stack, at the
U250's 76.8 GB/s and clock (the checked-in image, section 6). It is a 256-bit bridge because the
BCU1525's is; the U50's 8 channels were virtual (four 512-bit AXI4 pairs).

v2 is the one the card is for: the posted path widens from 256 to 512 bits (`NAT_XQB` 2 -> 1: two
32-byte writes a 128-byte beat instead of four), each channel gets its own 512-bit AXI3 bridge and
its own HBM port group, and the address map stripes the channel over its stack's four
pseudo-channels at 4 KiB. **The 153.6 GB/s is the AXI side's arithmetic** (8 ports x 64 B x
300 MHz); the HBM IP's own ports are 256 bits, so what the card sustains through the SmartConnects
is a measurement for a programmed run (none yet — section 7). The 100 MHz native side caps at
102.4 GB/s either way; 150 MHz is what lets 153.6 through, and it is a placement problem (section
2), not a clock change.

At the U250's measured 82 % of the link (63.1 GB/s, Qwen3.5-2B int8 at 33.1 tok/s) the v2
projection is ~2x: 1.904 GB of int8 weights at 153.6 GB/s is 80.7 tok/s at 100 %, so 65-80 tok/s
at 82 % (projection; fp4 1.249 GB: 100-115 against the U250's 46.7). All the same caveat: these
are projections from the U250's measured efficiency, not numbers from the U50.

## 5. Clocks

The U50 has **no general-purpose 300 MHz board clock** like the U250's: the board file lists the
100 MHz PCIe reference (AF9/AF8, a GT reference clock), the card management controller's 100 MHz
(`cmc_clk`, G17/G16, an ordinary GC pair) and the SFP references. One MMCM on `cmc_clk` drives
everything; the PCIe reference feeds XDMA only. That also keeps the fabric clocks, the HBM
initialization and the governor running while the link is down.

| clock | source | use |
|---|---|---|
| `cmc_clk` | G17/G16, 100 MHz LVDS | IBUFDS + BUFG -> the MMCM |
| `pcie_refclk` | AF9/AF8, 100 MHz | IBUFDS_GTE4: `O` (GTREFCLK) -> XDMA's `sys_clk_gt`, `ODIV2` -> XDMA's `sys_clk` |
| `core_clk` | MMCM VCO 1200 / 12 (100 MHz) | control side, governor |
| `acc_clk2x` | VCO / 6 (200 MHz) | the top's BUFGCE_DIV pair -> `acc_clk` 100 MHz |
| `aclk` | VCO / 4 (300 MHz) | the channel bridges and the HBM's `AXI_*_ACLK` |
| `xdma_aclk` | 250 MHz | XDMA |
| `hbmref` | VCO / 12 (100 MHz) | the HBM IP's `HBM_REF_CLK_0/1` and APB clocks |

Two DRCs decided this. `REQP-1929`: the GT's `O` output may only drive GTREFCLK, so the reference
cannot feed the fabric directly. `BFGTL-1`: two `BUFG_GT`s on the same clock input must share CE
and CLR, and XDMA's internal `bufg_gt_sysclk` already owns the reference's `ODIV2` with its own
`synchronizer` nets, which the fabric cannot copy. The `cmc_clk` path (a normal clock pin) avoids
both, and the clock wizard is `Global_buffer` because the `BUFG` is its input buffer. The HBM IP
takes its AXI clock from fabric (`aclk`, `USER_AXI_CLK_FREQ 300`); it has no 450 MHz `hbm_aclk`
to hand back in this configuration (that is the RDI subsystem's port, not this IP's). 150 MHz core
is VCO / 8, so the same MMCM with a different divide (the U250's `CORE_KHZ` knob).

The `cmc_clk` is the card management controller's own 100 MHz, declared by the platform's board
file (`cmc_clk`, 100 MHz); the platform's `hw.hpfm` also lists a fixed 100 MHz freerun reference.
Nothing in this tree can prove the CMC drives it on this particular card before the first
programmed run: if the MMCM never locks (`core_rstn` stays low, no PCIe), that is the first thing
to check. The fallback then is XDMA's `axi_aclk` (250 MHz) into the clock wizard, which changes
the MMCM's divides and probably `aclk`'s 300 MHz — see §7.

## 6. The bitstream (in the tree, 2026-12-02)

1. **The block design** `boards/alveo-u50/vivado/bd_wg_u50.tcl`: XDMA Gen3 x16 (the U250's
   settings, `PCIE4C_X1Y0`, `pl_link_cap_max_link_width X16`; no GT quad selection, which the IP
   caps at x8), the clock wizard above (fed from the CMC clock through IBUFDS + BUFG),
   `hbm:1.0` (`USER_HBM_STACK 2`, `USER_HBM_DENSITY 4GB`, `USER_APB_EN false`: 8 GB, 32
   pseudo-channels), the per-port SmartConnects (`sc_p<d>`, v2: 3 SIs — the port's two channels'
   512-bit AXI3 slaves at `aclk`, the host's at `xdma_aclk` — 8 MIs on `aclk`), the reset tree, the
   SYSMON and the control interconnect. `validate_bd_design` passes;
   the only warnings are `BD 41-927` on `hbm_0/AXI_*_ACLK` (the IP will not take a pin property
   change, but the pin's `FREQ_HZ 300000000` already equals `USER_AXI_CLK_FREQ 300`) and the
   SmartConnect's dangling arbitration nets.
2. **The top's HBM variant** `otpu_fpga_top_bcu_wg` + `OTPU_WG_HBM`: no `ddr4_*` pins, no MIG,
   no `otpu_mig_hmux`, no `DCIRESET`. In v2 the 8 bridges' AXI halves (`p_*`, 512-bit AXI3, no IDs)
   and the host's window (`S_AXI_H<d>`, gated and `remap_v2`'d, plus `d x 2 GiB`) go straight to
   `sc_p<d>`'s slaves; each bridge emits its channel's global ROT address itself. (v1 carried the
   four 512-bit AXI4 pairs' ports the same way, at `d x 2 GiB +` the old paired interleave.) The
   HBM initializes itself (`USER_APB_EN false`), so `calib` is the
   synchronized `apb_complete_0 && apb_complete_1` (level, 100 MHz APB -> `core_clk`), and the
   DRAM trips (`cattrip_0/1`) OR into the governor's over-temperature alarm. `mig_rst` and
   `dci_ok` are constant in this build. The card's `CATTRIP` strap (package pin J18) is a
   top-level output driven low, as AMD's HBM example does (DRC `PPURQ-1`: it must be an
   LVCMOS18 OBUF or ground).
3. **A 2-SLR floorplan** `boards/alveo-u50/constraints/alveo_u50_wg_floorplan.tcl`: the slice
   (`u_sys/u_board` and the 8 bridge core halves) in `WG_SLR` (default 1, away from the HBM's AXI
   interfaces in SLR0); the bridges' AXI halves stay with the placer beside their HBM ports, across
   the SLR crossing (the `RLY` pipelines). The top's CDC file
   `alveo_u50_wg_top.tcl` constrains the HBM levels and the posted-beat counts.
4. **The 100 MHz implementation** (built 2026-12-02, `CORE_MHZ=100`, `OUT_DIR` on this host):
   synthesis 8:49, implementation 59 min (route 25 min). `route_design` completes, **DRC 0 errors**
   and `report_timing_summary` reads **WNS +0.002 ns / WHS +0.008 ns, TNS and THS 0**, 2,283,443
   setup endpoints (WPWS 0.000, no failures; pulse-width skew checks 0). The bitstream is
   `otpu.bit`, 47,148,437 bytes (44.95 MiB, compressed).
   Per SLR (routed): SLR0 48,953 CLB sites (89.07 %), 237,493 LUT (54.01 %), 347,867 FF (39.56 %),
   86 RAMB36 (12.80 %), 0 URAM, 0 DSP — XDMA, the HBM IP and the four SmartConnects; SLR1 41,037
   CLB (75.99 %), 190,485 LUT (44.09 %), 196,710 FF (22.77 %), 329.5 RAMB36 (49.03 %), 156 URAM
   (48.75 %), 1,502 DSP (48.89 %) — the slice and the MXU. 5,757 nets cross the SLRs (24.99 %):
   3,246 SLR0 -> SLR1, 2,511 SLR1 -> SLR0.
   The 2 ps is **not** our logic and not `core_clk` (WNS 4.264 ns): it is inside Xilinx's
   `sc_p1` SmartConnect at 300 MHz — an XPM FIFO `doutb_reg[171]` at SLICE_X58Y104 to a
   switchboard `pipe_reg[1][371]` at SLICE_X102Y3, 2.793 ns of the 3.019 ns in routing, a 44-column
   detour. `acc_clk` closes at 1.083, `xdma_aclk` at 0.015. So the image is functionally closed for
   bring-up, but the SmartConnect's placement (SLR0 is at 89 % CLB sites) is the thing to improve
   before calling it a production image; the options are a pblock for `sc_p<d>` in SLR0 (risk: SLR0's
   occupancy), a different seed/strategy, or `aclk` at 250 MHz (64 GB/s against the 76.8 target).
   The build emits **no `.mcs`**: `run_vivado.sh` sets `OTPU_NO_MCS=1`, because the card's flash
   layout (part, size, bus width, base-image address) has not been read (see §7). `make_wg.py`'s
   U50 `mcs_addr` (the U250's `0x01002000`) is therefore unused, not validated: `post_impl.tcl`
   refuses to write an `.mcs` for `xcu50*` unless the address is given explicitly in
   `OTPU_MCS_ADDR`.
5. **Programming** — see below.

## 7. Programming (not attempted)

The U50 has **no JTAG port and no flashless boot**: a full image (our own PCIe + HBM subsystem)
is the card's base image and goes in with `xbmgmt program` over PCIe, persistently. That is
recoverable only while a management function enumerates; if the image's PCIe does not come up, the
card needs the platform's recovery path (in the U50's case, the golden image / recovery jumper —
**not yet verified on this card**). This is why the U250 was brought up over JTAG first.

Consequences for the port:

- every step up to a built `.bit` is safe and is what this branch does;
- the build emits **only `otpu.bit`** (`OTPU_NO_MCS=1`, §6.4): the flash image needs the card's
  flash layout (part, size, bus width, and where the base image starts) read from the card first —
  that is `xbmgmt examine -r config` on the stock shell, at the same time as the recovery check.
  `make_wg.py`'s U50 `mcs_addr` (inherited from the U250: `0x01002000`) is unused and unverified;
- the first card run needs an explicit decision plus a verified recovery path (the stock shell's
  BDF and `xbmgmt` output are recorded in `docs/alveo_u250.md` §"The U50");
- until then the machine can be exercised on the **ISA simulator** (`opentpu.isasim` with the U50
  target's Config) and on the U250 with the same slice, which is what the target's tests do.

The first programmed run's first question is the fabric clock: the image takes it from the CMC's
`cmc_clk` (G17/G16, §5). If that clock is absent on the card, nothing starts (no MMCM lock, no
PCIe). This image has no LED and no UART (`OTPU_WG_NOBMC`), so the observation is the function
appearing on the host's bus — `lspci -d 10ee:7028` (vendor `10ee`, device `7028`, subsystem
`10ee:4f54`, §6.1) — and then the host stack's probe. The second question is the HBM
initialization (`apb_complete_0/1` -> `calib`), which needs no host action; after that the
governor's `ID`/`GO` registers at the XDMA BAR are the first reads (the same sequence as the
U250's `make bringup BRINGUP_ARGS=...`).

## 8. The host and the driver

The image would enumerate as its own PCIe endpoint (`10ee:7028`, as the U250's does) and the host
stack would use `/dev/xdma1` (the U250 is `xdma0`), `otpu-setup --rescan` picking it up. The
channel map the driver needs is the one in §3: 8 channels, 1 GiB each, 128-byte beats — the same
`channel_map` shape as the U250's, so no driver change beyond the device name.

## 9. Build

    make -C boards/alveo-u50 pins     # regenerate the two XDC from the platform's board file
    make -C boards/alveo-u50 bd       # the block design only (minutes; validate_bd_design)
    make -C boards/alveo-u50 synth    # 100 MHz, JOBS 2, SYNTH_THREADS 4
    make -C boards/alveo-u50 impl     # then build/vivado_alveo_u50_wg/otpu.bit

`run_vivado.sh` runs the BCU1525 WG flow on the U50's part; `make_wg.py`'s `BOARDS["alveo-u50"]`
gives the part, the board's constraint directory, `WG_BD` (`bd_wg_u50.tcl`), `WG_HBM` and the two
SLRs. The first image is **100 MHz**; the 2-SLR timing risk (§2) is why, not the HBM.
