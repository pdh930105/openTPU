# Block design "otpu_bdw" for the Alveo U50 (XCU50, 8 GB HBM2; create_project_wg.tcl, targets/
# alveo-u50.toml, docs/alveo_u50.md): the HBM variant of bd_wg.tcl. PCIe (XDMA, Gen3 x16), the
# clocks, resets, the SYSMON, the control interconnect, XDMA's DMA split onto the four HBM ports,
# and the 32 HBM pseudo-channels (AMD's "hbm" IP, 4 GB a stack, 2 stacks: 8 GB) behind four
# SmartConnects, one a port.
#
# The HBM IP is the plain "hbm:1.0", not the Vitis shell's hbm_memory_subsystem:2.0 (RDI-only: it
# cannot be instantiated in a plain project). Its AXI side is AXI3, 256 bits; one pseudo-channel
# (256 MiB) a port, 32 of them. The U50's memory plan (docs/alveo_u50.md): the WG accelerator's 8
# channels (otpu_bcu_wg_sys's 8 AXI3 bridges, S_AXI_P<d>_<c>) and the host's DMA (S_AXI_H<d>)
# share port d's SmartConnect (3 SIs), which fans out to pseudo-channels 8d .. 8d+7 (M00 .. M07),
# each a 256 MiB segment at its fixed address: the global 33-bit address d x 2 GiB + k x 256 MiB.
#
# Address: the top (otpu_fpga_top_bcu_wg, OTPU_WG_HBM) remaps the host's window into that global
# form, and each bridge emits it itself (otpu_hbm_ac's ROT map). Channel j = 2 d + c, byte o of its
# 1 GiB at {j, o[29], o[12], o[28:13], o[11:0]}: the four pseudo-channels at {o[29], o[12]} (the
# segment's bits 29:28), each a 4 KiB interleave (the low 12 bits in place, the page's 16 bits above
# them), so a linear stream keeps two pseudo-channels busy, 64 bytes a cycle. The host's DMA takes
# the same permutation (remap_v2) and reaches channel j at j x 1 GiB, as the WG targets' layout has
# it.
#
# External interfaces:
#   M_AXI_CTL / M_AXI_GOV / M_AXI_BMC   AXI4-Lite masters -> the accelerator's control registers,
#                                       the governor, the BMC's UART (BAR0 0..0x2FFFF, core_clk)
#   M_AXI_DMA<d>  AXI4 masters, 512 bits, no IDs, 64-bit addresses, xdma_aclk: XDMA's DMA (and
#                 jtag_axi_1's) for port d, card addresses d x 2 GiB .. (d+1) x 2 GiB; the top gates
#                 it and sends it, remapped, to S_AXI_H<d>
#   S_AXI_H<d>    AXI4 slaves, 512 bits, no IDs, 33-bit addresses, xdma_aclk: the top's host
#                 bursts for port d (gate, remap and the port's d x 2 GiB already applied), S01 of
#                 sc_p<d> (the clock crossing), decoding the same 8 pseudo-channels as the pair
#   S_AXI_P<d>_<c> AXI3 slaves, 512 bits, no IDs, 33-bit addresses, aclk: port d's two channels
#                 (otpu_bcu_wg_sys's m_*, the bridge's global one), S00/S01 of sc_p<d>, each
#                 decoding its stack's 4 pseudo-channels (the other 4 unused)
#   sc_rstn<d>    port d's AXI path in reset (aclk, active low; the top's: the port is live)
#   hbm_done0/1   the HBM's APB initialization complete (1 per stack)
#   hbm_cattrip0/1 the HBM's DRAM over-temperature trips
#   hbm_temp0/1   the HBM's DRAM temperature (7 bits each, 0..127 C)
# Clocks: the PCIe reference (100 MHz, a GT reference: XDMA's sys_clk/sys_clk_gt only) and the
# card's own 100 MHz CMC clock (cmc_clk G17/G16: an ordinary GC pair through IBUFDS + BUFG), which
# feeds the clock wizard: VCO 1200 MHz (12 x 100), core_clk at CORE_MHZ (an even divide), acc_clk2x
# at twice it (unbuffered: the top's BUFGCE_DIV pair), aclk 300 MHz (the HBM's AXI clocks) and
# hbmref 100 MHz (the HBM's HBM_REF_CLK_0/1). The fabric clock does not depend on the PCIe link:
# the reference's ODIV2 may only feed one BUFG_GT and XDMA already owns it (DRC BFGTL-1). The HBM
# also takes APB_0/1_PCLK/PRESET_N (USER_APB_EN false: it initializes itself) and reports
# apb_complete_0/1.
# XDMA's GT block: PCIE4C_X1Y0 (the U50's PCIe lanes, GTYE4_CHANNEL_X1Y0..X1Y15: the top's pins),
# en_gt_selection off (the IP places the 16 lanes of the block itself; the 225/226 selection is
# capped at x8).
#
# validate_bd_design passes with only two benign warning families: BD 41-927 on hbm_0/AXI_*_ACLK
# (the IP refuses a pin property change; the pin's FREQ_HZ 300000000 already equals
# USER_AXI_CLK_FREQ 300) and the SmartConnects' dangling arbitration interface nets.
#
# Variables (set before sourcing): CORE_MHZ (default 100; 150). Environment: PCIE_LANES (16; 8).
# bd_wg.tcl's WG_S / WG_CAW / WG_MAW / WG_MEM_* are the DDR4 build's and are not read here.

proc ip_vlnv {name} {
  set defs [lsort -decreasing [get_ipdefs -all "xilinx.com:ip:${name}:*"]]
  if {[llength $defs] == 0} { error "IP $name not found in this Vivado installation" }
  return [lindex $defs 0]
}

create_bd_design otpu_bdw
current_bd_design otpu_bdw

if {![info exists CORE_MHZ]} { set CORE_MHZ 100 }
set VCO 1200
set CORE_DIV [expr {round(double($VCO) / $CORE_MHZ)}]
if {$CORE_DIV % 2 || abs($VCO / double($CORE_DIV) - $CORE_MHZ) > 0.01} {
  error "bd_wg_u50.tcl: core_clk needs an even integer divide of the ${VCO} MHz VCO (acc_clk2x at half of it), not $CORE_MHZ MHz"
}
set CORE_HZ [expr {$VCO * 1000000 / $CORE_DIV}]
set CLK2X_HZ [expr {2 * $CORE_HZ}]
set ACLK_HZ 300000000
set PCIE_LANES [expr {[info exists ::env(PCIE_LANES)] && $::env(PCIE_LANES) ne "" ? $::env(PCIE_LANES) : 16}]
if {$PCIE_LANES ni {8 16}} { error "bd_wg_u50.tcl: PCIE_LANES $PCIE_LANES (8 or 16)" }
set AXI_BITS [expr {$PCIE_LANES == 16 ? 512 : 256}]
set XDMA_MHZ 250
set XDMA_HZ [expr {$XDMA_MHZ * 1000000}]
set HBM_GIB 8
# a port's 8 pseudo-channels, 256 MiB each
set PORT_GIB 2
puts "bd_wg_u50: core_clk $CORE_HZ Hz (divide $CORE_DIV), acc_clk2x $CLK2X_HZ, aclk $ACLK_HZ; Gen3 x$PCIE_LANES, $AXI_BITS bits"

# ------------------------------------------------------------------ external ports
set pcie_refclk [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:diff_clock_rtl:1.0 pcie_refclk]
set_property CONFIG.FREQ_HZ 100000000 $pcie_refclk
# the card's 100 MHz CMC clock: the fabric clock (independent of the PCIe link)
set cmc_clk [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:diff_clock_rtl:1.0 cmc_clk]
set_property CONFIG.FREQ_HZ 100000000 $cmc_clk
create_bd_port -dir I -type rst pcie_perstn
set_property CONFIG.POLARITY ACTIVE_LOW [get_bd_ports pcie_perstn]
foreach p {core_clk acc_clk2x aclk xdma_aclk} { create_bd_port -dir O -type clk $p }
create_bd_port -dir O -type rst core_rstn
create_bd_port -dir O -type rst xdma_aresetn
create_bd_port -dir O temp_alarm
create_bd_port -dir O ot_alarm
create_bd_port -dir O -from 9 -to 0 device_temp
create_bd_port -dir O pcie_link_up
create_bd_port -dir O hbm_done0
create_bd_port -dir O hbm_done1
create_bd_port -dir O hbm_cattrip0
create_bd_port -dir O hbm_cattrip1
create_bd_port -dir O -from 6 -to 0 hbm_temp0
create_bd_port -dir O -from 6 -to 0 hbm_temp1
foreach d {0 1 2 3} {
  create_bd_port -dir I -type rst sc_rstn$d
  set_property CONFIG.POLARITY ACTIVE_LOW [get_bd_ports sc_rstn$d]
}

set lites {M_AXI_CTL M_AXI_BMC M_AXI_GOV}
foreach p $lites {
  set m [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 $p]
  set_property -dict [list CONFIG.PROTOCOL AXI4LITE CONFIG.DATA_WIDTH 32 CONFIG.ADDR_WIDTH 32 \
    CONFIG.HAS_BURST 0 CONFIG.HAS_LOCK 0 CONFIG.HAS_PROT 0 CONFIG.HAS_CACHE 0 CONFIG.HAS_QOS 0 \
    CONFIG.HAS_REGION 0 CONFIG.FREQ_HZ $CORE_HZ] $m
}
set dmas {}
set hosts {}
set pairs {}
foreach d {0 1 2 3} {
  set m [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 M_AXI_DMA$d]
  set_property -dict [list CONFIG.PROTOCOL AXI4 CONFIG.DATA_WIDTH $AXI_BITS CONFIG.ADDR_WIDTH 64 \
    CONFIG.HAS_BURST 0 CONFIG.HAS_LOCK 0 CONFIG.HAS_PROT 0 CONFIG.HAS_CACHE 0 \
    CONFIG.HAS_QOS 0 CONFIG.HAS_REGION 0 CONFIG.FREQ_HZ $XDMA_HZ] $m
  lappend dmas M_AXI_DMA$d
  # the host's window: the top's gate, remap and the port's d x 2 GiB (full-width INCR bursts)
  set h [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 S_AXI_H$d]
  set_property -dict [list CONFIG.PROTOCOL AXI4 CONFIG.DATA_WIDTH $AXI_BITS CONFIG.ADDR_WIDTH 33 \
    CONFIG.ID_WIDTH 0 CONFIG.HAS_LOCK 0 CONFIG.HAS_PROT 0 CONFIG.HAS_CACHE 0 CONFIG.HAS_QOS 0 \
    CONFIG.HAS_REGION 0 CONFIG.SUPPORTS_NARROW_BURST 0 CONFIG.FREQ_HZ $XDMA_HZ] $h
  lappend hosts S_AXI_H$d
  # port d's two channels: each its own AXI3 slave (a bridge's 64-byte beats, no IDs)
  foreach c {0 1} {
    set p [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 S_AXI_P${d}_$c]
    set_property -dict [list CONFIG.PROTOCOL AXI3 CONFIG.DATA_WIDTH 512 CONFIG.ADDR_WIDTH 33 \
      CONFIG.ID_WIDTH 0 CONFIG.HAS_LOCK 0 CONFIG.HAS_PROT 0 CONFIG.HAS_CACHE 0 CONFIG.HAS_QOS 0 \
      CONFIG.HAS_REGION 0 CONFIG.SUPPORTS_NARROW_BURST 0 CONFIG.FREQ_HZ $ACLK_HZ] $p
    lappend pairs S_AXI_P${d}_$c
  }
}
set_property CONFIG.ASSOCIATED_BUSIF [join $lites :] [get_bd_ports core_clk]
set_property CONFIG.ASSOCIATED_RESET {core_rstn} [get_bd_ports core_clk]
set_property CONFIG.ASSOCIATED_BUSIF [join [concat $dmas $hosts] :] [get_bd_ports xdma_aclk]
set_property CONFIG.ASSOCIATED_RESET {xdma_aresetn} [get_bd_ports xdma_aclk]
set_property CONFIG.ASSOCIATED_BUSIF [join $pairs :] [get_bd_ports aclk]
set_property CONFIG.ASSOCIATED_RESET {sc_rstn0:sc_rstn1:sc_rstn2:sc_rstn3} [get_bd_ports aclk]
foreach {p f} [list core_clk $CORE_HZ acc_clk2x $CLK2X_HZ aclk $ACLK_HZ xdma_aclk $XDMA_HZ] {
  set_property CONFIG.FREQ_HZ $f [get_bd_ports $p]
}

# ------------------------------------------------------------------ the clocks
# PCIe reference (AF9/AF8, 100 MHz): IBUFDS_GTE4; its O (GTREFCLK) -> XDMA's sys_clk_gt and its
# ODIV2 -> XDMA's sys_clk. The GT's O may only drive GTREFCLK (DRC REQP-1929), and a second
# BUFG_GT on the same ODIV2 would have to share XDMA's internal CE/CLR nets (DRC BFGTL-1: XDMA's
# bufg_gt_sysclk owns them), so the fabric clock comes from the card's CMC clock instead: an
# ordinary GC pair (G17/G16) through IBUFDS + BUFG.
set ibuf [create_bd_cell -type ip -vlnv [ip_vlnv util_ds_buf] refclk_buf]
set_property CONFIG.C_BUF_TYPE {IBUFDSGTE} $ibuf
connect_bd_intf_net $pcie_refclk [get_bd_intf_pins refclk_buf/CLK_IN_D]
set cmcb [create_bd_cell -type ip -vlnv [ip_vlnv util_ds_buf] cmc_buf]
set_property CONFIG.C_BUF_TYPE {IBUFDS} $cmcb
connect_bd_intf_net $cmc_clk [get_bd_intf_pins cmc_buf/CLK_IN_D]
set cmcg [create_bd_cell -type ip -vlnv [ip_vlnv util_ds_buf] cmc_g]
set_property CONFIG.C_BUF_TYPE {BUFG} $cmcg
connect_bd_net [get_bd_pins cmc_buf/IBUF_OUT] [get_bd_pins cmc_g/BUFG_I]

# ------------------------------------------------------------------ clocks and resets
set clk [create_bd_cell -type ip -vlnv [ip_vlnv clk_wiz] clk_wiz_0]
set_property -dict [list \
  CONFIG.PRIM_IN_FREQ {100.000} CONFIG.PRIM_SOURCE {Global_buffer} \
  CONFIG.USE_RESET {false} CONFIG.USE_LOCKED {true} CONFIG.NUM_OUT_CLKS {4} \
  CONFIG.CLKOUT1_REQUESTED_OUT_FREQ [expr {$CLK2X_HZ / 1.0e6}] CONFIG.CLK_OUT1_PORT {acc_clk2x} \
  CONFIG.CLKOUT1_DRIVES {No_buffer} \
  CONFIG.CLKOUT2_USED {true} CONFIG.CLKOUT2_REQUESTED_OUT_FREQ [expr {$CORE_HZ / 1.0e6}] \
  CONFIG.CLKOUT2_REQUESTED_PHASE {0.000} CONFIG.CLK_OUT2_PORT {core_clk} \
  CONFIG.CLKOUT3_USED {true} CONFIG.CLKOUT3_REQUESTED_OUT_FREQ {300.000} CONFIG.CLK_OUT3_PORT {aclk} \
  CONFIG.CLKOUT4_USED {true} CONFIG.CLKOUT4_REQUESTED_OUT_FREQ {100.000} CONFIG.CLK_OUT4_PORT {hbmref} \
] $clk
connect_bd_net [get_bd_pins cmc_g/BUFG_O] [get_bd_pins clk_wiz_0/clk_in1]
# the VCO 1200 MHz (12 x the 100 MHz reference) and the divides, whatever the wizard would pick
set want [dict create core_clk $CORE_HZ acc_clk2x $CLK2X_HZ aclk $ACLK_HZ]
set_property -dict [list CONFIG.OVERRIDE_MMCM {true} CONFIG.MMCM_DIVCLK_DIVIDE {1} \
  CONFIG.MMCM_CLKFBOUT_MULT_F [format %.3f [expr {$VCO / 100.0}]] \
  CONFIG.MMCM_CLKOUT0_DIVIDE_F [format %.3f [expr {$CORE_DIV / 2.0}]] \
  CONFIG.MMCM_CLKOUT1_DIVIDE $CORE_DIV CONFIG.MMCM_CLKOUT2_DIVIDE 4 \
  CONFIG.MMCM_CLKOUT3_DIVIDE 12] $clk
dict for {p f} $want {
  set got [get_property CONFIG.FREQ_HZ [get_bd_pins clk_wiz_0/$p]]
  if {$got != $f} { error "bd_wg_u50.tcl: the clock wizard makes $p at $got Hz, not $f" }
  connect_bd_net [get_bd_pins clk_wiz_0/$p] [get_bd_ports $p]
}
# hbmref (100 MHz, the HBM's HBM_REF_CLK_0/1 and APB clocks) is internal only
set got [get_property CONFIG.FREQ_HZ [get_bd_pins clk_wiz_0/hbmref]]
if {$got != 100000000} { error "bd_wg_u50.tcl: the clock wizard makes hbmref at $got Hz, not 100 MHz" }
if {[get_bd_pins -quiet clk_wiz_0/acc_clk2x_ce] ne ""} { error "bd_wg_u50.tcl: acc_clk2x buffered" }

# core reset: until the MMCM locks, and while the host asserts PCIe PERST#
set rst_core [create_bd_cell -type ip -vlnv [ip_vlnv proc_sys_reset] rst_core]
connect_bd_net [get_bd_pins clk_wiz_0/core_clk] [get_bd_pins rst_core/slowest_sync_clk]
connect_bd_net [get_bd_pins clk_wiz_0/locked] [get_bd_pins rst_core/dcm_locked]
connect_bd_net [get_bd_ports pcie_perstn] [get_bd_pins rst_core/ext_reset_in]
connect_bd_net [get_bd_pins rst_core/peripheral_aresetn] [get_bd_ports core_rstn]
# the HBM's APB domain reset (hbmref, 100 MHz)
set rst_hbm [create_bd_cell -type ip -vlnv [ip_vlnv proc_sys_reset] rst_hbm]
connect_bd_net [get_bd_pins clk_wiz_0/hbmref] [get_bd_pins rst_hbm/slowest_sync_clk]
connect_bd_net [get_bd_pins clk_wiz_0/locked] [get_bd_pins rst_hbm/dcm_locked]
connect_bd_net [get_bd_ports pcie_perstn] [get_bd_pins rst_hbm/ext_reset_in]

# ------------------------------------------------------------------ PCIe: XDMA, Gen3 x16 (x8)
set xdma [create_bd_cell -type ip -vlnv [ip_vlnv xdma] xdma_0]
set cfg [list \
  CONFIG.mode_selection {Advanced} \
  CONFIG.pl_link_cap_max_link_width "X$PCIE_LANES" \
  CONFIG.pl_link_cap_max_link_speed {8.0_GT/s} \
  CONFIG.axi_data_width "${AXI_BITS}_bit" \
  CONFIG.axisten_freq $XDMA_MHZ \
  CONFIG.ref_clk_freq {100_MHz} \
  CONFIG.pcie_blk_locn {PCIE4C_X1Y0} \
  CONFIG.pf0_device_id {7028} \
  CONFIG.pf0_class_code_base {12} CONFIG.pf0_class_code_sub {00} \
  CONFIG.pf0_class_code_interface {00} \
  CONFIG.pf0_subsystem_vendor_id {10EE} CONFIG.pf0_subsystem_id {4F54} \
  CONFIG.pf0_revision_id {01} \
  CONFIG.xdma_rnum_chnl {1} CONFIG.xdma_wnum_chnl {1} CONFIG.xdma_rnum_rids {8} \
  CONFIG.axilite_master_en {true} CONFIG.axilite_master_size {1} \
  CONFIG.axilite_master_scale {Megabytes} \
  CONFIG.pciebar2axibar_axil_master {0x00000000} \
  CONFIG.xdma_axi_intf_mm {AXI_Memory_Mapped} \
  CONFIG.plltype {QPLL1} \
]
if {[catch {set_property -dict $cfg $xdma} e]} { error "bd_wg_u50.tcl: XDMA config: $e" }
connect_bd_net [get_bd_pins refclk_buf/IBUF_DS_ODIV2] [get_bd_pins xdma_0/sys_clk]
connect_bd_net [get_bd_pins refclk_buf/IBUF_OUT] [get_bd_pins xdma_0/sys_clk_gt]
connect_bd_net [get_bd_ports pcie_perstn] [get_bd_pins xdma_0/sys_rst_n]
make_bd_intf_pins_external [get_bd_intf_pins xdma_0/pcie_mgt]
set_property NAME pcie_mgt [get_bd_intf_ports -of [get_bd_intf_nets -of [get_bd_intf_pins xdma_0/pcie_mgt]]]
connect_bd_net [get_bd_pins xdma_0/user_lnk_up] [get_bd_ports pcie_link_up]
connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_ports xdma_aclk]
connect_bd_net [get_bd_pins xdma_0/axi_aresetn] [get_bd_ports xdma_aresetn]

# XDMA's DMA (and jtag_axi_1's) onto the four HBM ports, in xdma_aclk, at XDMA's width
set scd [create_bd_cell -type ip -vlnv [ip_vlnv smartconnect] sc_dma]
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {4} CONFIG.NUM_CLKS {1}] $scd
connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_pins sc_dma/aclk]
connect_bd_net [get_bd_pins xdma_0/axi_aresetn] [get_bd_pins sc_dma/aresetn]
connect_bd_intf_net [get_bd_intf_pins xdma_0/M_AXI] [get_bd_intf_pins sc_dma/S00_AXI]
set jtd [create_bd_cell -type ip -vlnv [ip_vlnv jtag_axi] jtag_axi_1]
set_property -dict [list CONFIG.PROTOCOL {0} CONFIG.M_AXI_ADDR_WIDTH {64} \
  CONFIG.M_AXI_DATA_WIDTH {32}] $jtd
connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_pins jtag_axi_1/aclk]
connect_bd_net [get_bd_pins xdma_0/axi_aresetn] [get_bd_pins jtag_axi_1/aresetn]
connect_bd_intf_net [get_bd_intf_pins jtag_axi_1/M_AXI] [get_bd_intf_pins sc_dma/S01_AXI]
foreach d {0 1 2 3} {
  connect_bd_intf_net [get_bd_intf_pins sc_dma/M0${d}_AXI] [get_bd_intf_ports M_AXI_DMA$d]
}

# ------------------------------------------------------------------ the HBM
set hbm [create_bd_cell -type ip -vlnv [ip_vlnv hbm] hbm_0]
set_property -dict [list CONFIG.USER_HBM_STACK {2} CONFIG.USER_HBM_DENSITY {4GB} \
  CONFIG.USER_AXI_CLK_FREQ 300 CONFIG.USER_AXI_INPUT_CLK_FREQ 100 \
  CONFIG.USER_HBM_REF_CLK_0 100 CONFIG.USER_HBM_REF_CLK_1 100 \
  CONFIG.USER_APB_EN {false}] $hbm
foreach {k want} {USER_HBM_STACK 2 USER_HBM_DENSITY 4GB USER_AXI_CLK_FREQ 300 \
                  USER_HBM_REF_CLK_0 100 USER_HBM_REF_CLK_1 100} {
  set got [get_property CONFIG.$k $hbm]
  if {$got ne $want} { error "hbm_0: $k is '$got', expected '$want'" }
}
foreach i {0 1} {
  connect_bd_net [get_bd_pins clk_wiz_0/hbmref] [get_bd_pins hbm_0/HBM_REF_CLK_$i]
  connect_bd_net [get_bd_pins clk_wiz_0/hbmref] [get_bd_pins hbm_0/APB_${i}_PCLK]
  connect_bd_net [get_bd_pins rst_hbm/peripheral_aresetn] [get_bd_pins hbm_0/APB_${i}_PRESET_N]
  connect_bd_net [get_bd_pins hbm_0/apb_complete_$i] [get_bd_ports hbm_done$i]
  connect_bd_net [get_bd_pins hbm_0/DRAM_${i}_STAT_CATTRIP] [get_bd_ports hbm_cattrip$i]
  connect_bd_net [get_bd_pins hbm_0/DRAM_${i}_STAT_TEMP] [get_bd_ports hbm_temp$i]
}
foreach d {0 1 2 3} {
  # port d: its two channels' slaves (S00 and S01, aclk: each a 512-bit AXI3 port from its bridge,
  # the address the bridge's global one) and the host's DMA (S02, xdma_aclk) into 8
  # pseudo-channels (aclk); one SmartConnect does the clock crossing and the 512 -> 256 widening
  set sc [create_bd_cell -type ip -vlnv [ip_vlnv smartconnect] sc_p$d]
  set_property -dict [list CONFIG.NUM_SI {3} CONFIG.NUM_MI {8} CONFIG.NUM_CLKS {2}] $sc
  connect_bd_net [get_bd_pins clk_wiz_0/aclk] [get_bd_pins sc_p$d/aclk]
  connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_pins sc_p$d/aclk1]
  connect_bd_net [get_bd_ports sc_rstn$d] [get_bd_pins sc_p$d/aresetn]
  connect_bd_intf_net [get_bd_intf_ports S_AXI_P${d}_0] [get_bd_intf_pins sc_p$d/S00_AXI]
  connect_bd_intf_net [get_bd_intf_ports S_AXI_P${d}_1] [get_bd_intf_pins sc_p$d/S01_AXI]
  connect_bd_intf_net [get_bd_intf_ports S_AXI_H$d] [get_bd_intf_pins sc_p$d/S02_AXI]
  for {set k 0} {$k < 8} {incr k} {
    set mi [expr {8 * $d + $k}]
    set mi_name [format M%02d_AXI $k]
    set hp [format SAXI_%02d $mi]
    connect_bd_intf_net [get_bd_intf_pins sc_p$d/$mi_name] [get_bd_intf_pins hbm_0/$hp]
    connect_bd_net [get_bd_pins clk_wiz_0/aclk] [get_bd_pins [format hbm_0/AXI_%02d_ACLK $mi]]
    connect_bd_net [get_bd_ports sc_rstn$d] [get_bd_pins [format hbm_0/AXI_%02d_ARESET_N $mi]]
    set seg [get_bd_addr_segs hbm_0/$hp/HBM_MEM[format %02d $mi]]
    set off [format 0x%08X [expr {$d * 0x80000000 + $k * 0x10000000}]]
    foreach si [list S_AXI_P${d}_0 S_AXI_P${d}_1 S_AXI_H$d] {
      assign_bd_address -offset $off -range 256M \
        -target_address_space [get_bd_addr_spaces $si] $seg -force
    }
  }
}

# ------------------------------------------------------------------ SYSMON (die temperature)
set sysmon [create_bd_cell -type ip -vlnv [ip_vlnv system_management_wiz] sysmon]
set OT_UP 84.0
set OT_DOWN 65.0
set ALM_UP 80.0
set ALM_DOWN 70.0
set_property -dict [list CONFIG.INTERFACE_SELECTION {Enable_AXI} \
  CONFIG.DCLK_FREQUENCY [expr {int(ceil($CORE_HZ / 1.0e6))}] \
  CONFIG.SEQUENCER_MODE {Continuous} CONFIG.CHANNEL_ENABLE_VP_VN {false} \
  CONFIG.ENABLE_TEMP_BUS {true} \
  CONFIG.OT_ALARM {true} CONFIG.TEMPERATURE_ALARM_OT_TRIGGER $OT_UP \
  CONFIG.TEMPERATURE_ALARM_OT_RESET $OT_DOWN \
  CONFIG.USER_TEMP_ALARM {true} CONFIG.TEMPERATURE_ALARM_TRIGGER $ALM_UP \
  CONFIG.TEMPERATURE_ALARM_RESET $ALM_DOWN \
  CONFIG.VCCINT_ALARM {false} CONFIG.VCCAUX_ALARM {false}] $sysmon
foreach {k want} [list OT_ALARM true TEMPERATURE_ALARM_OT_TRIGGER $OT_UP \
                       TEMPERATURE_ALARM_OT_RESET $OT_DOWN USER_TEMP_ALARM true \
                       TEMPERATURE_ALARM_TRIGGER $ALM_UP TEMPERATURE_ALARM_RESET $ALM_DOWN] {
  set got [get_property CONFIG.$k $sysmon]
  if {$got != $want} { error "sysmon: $k is $got, expected $want" }
}
foreach {pin port} {ot_out ot_alarm user_temp_alarm_out temp_alarm} {
  if {[get_bd_pins -quiet sysmon/$pin] eq ""} {
    error "sysmon: no pin $pin (its pins: [get_bd_pins -of [get_bd_cells sysmon]])"
  }
  connect_bd_net [get_bd_pins sysmon/$pin] [get_bd_ports $port]
}
connect_bd_net [get_bd_pins clk_wiz_0/core_clk] [get_bd_pins sysmon/s_axi_aclk]
connect_bd_net [get_bd_pins rst_core/peripheral_aresetn] [get_bd_pins sysmon/s_axi_aresetn]
connect_bd_net [get_bd_pins sysmon/temp_out] [get_bd_ports device_temp]

# ------------------------------------------------------------------ control interconnect
set scl [create_bd_cell -type ip -vlnv [ip_vlnv smartconnect] sc_ctl]
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {4} CONFIG.NUM_CLKS {2}] $scl
connect_bd_net [get_bd_pins xdma_0/axi_aclk] [get_bd_pins sc_ctl/aclk]
connect_bd_net [get_bd_pins clk_wiz_0/core_clk] [get_bd_pins sc_ctl/aclk1]
connect_bd_net [get_bd_pins rst_core/peripheral_aresetn] [get_bd_pins sc_ctl/aresetn]
connect_bd_intf_net [get_bd_intf_pins xdma_0/M_AXI_LITE] [get_bd_intf_pins sc_ctl/S00_AXI]
set jtl [create_bd_cell -type ip -vlnv [ip_vlnv jtag_axi] jtag_axi_0]
set_property -dict [list CONFIG.PROTOCOL {2} CONFIG.M_AXI_ADDR_WIDTH {32} \
  CONFIG.M_AXI_DATA_WIDTH {32}] $jtl
connect_bd_net [get_bd_pins clk_wiz_0/core_clk] [get_bd_pins jtag_axi_0/aclk]
connect_bd_net [get_bd_pins rst_core/peripheral_aresetn] [get_bd_pins jtag_axi_0/aresetn]
connect_bd_intf_net [get_bd_intf_pins jtag_axi_0/M_AXI] [get_bd_intf_pins sc_ctl/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_ctl/M00_AXI] [get_bd_intf_ports M_AXI_CTL]
connect_bd_intf_net [get_bd_intf_pins sc_ctl/M01_AXI] [get_bd_intf_pins sysmon/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins sc_ctl/M02_AXI] [get_bd_intf_ports M_AXI_BMC]
connect_bd_intf_net [get_bd_intf_pins sc_ctl/M03_AXI] [get_bd_intf_ports M_AXI_GOV]

# ------------------------------------------------------------------ address map
# BAR0: 0x00000 the control registers, 0x10000 the governor, 0x20000 the BMC's UART bridge,
# 0x30000 the SYSMON. The card's DMA addresses: port d at d x 2 GiB (M_AXI_DMA<d>; the top strips
# the window, remaps and adds the port's d x 2 GiB). Port d's memory (S_AXI_P<d> and S_AXI_H<d>,
# sc_p<d>'s two slaves): pseudo-channels 8d..8d+7 at their fixed global addresses d x 2 GiB + k x
# 256 MiB.
foreach lite [list [get_bd_addr_spaces xdma_0/M_AXI_LITE] [get_bd_addr_spaces jtag_axi_0/Data]] {
  assign_bd_address -offset 0x00000000 -range 64K -target_address_space $lite [get_bd_addr_segs M_AXI_CTL/Reg] -force
  assign_bd_address -offset 0x00010000 -range 64K -target_address_space $lite [get_bd_addr_segs M_AXI_GOV/Reg] -force
  assign_bd_address -offset 0x00020000 -range 64K -target_address_space $lite [get_bd_addr_segs M_AXI_BMC/Reg] -force
  assign_bd_address -offset 0x00030000 -range 64K -target_address_space $lite \
    [get_bd_addr_segs -of [get_bd_intf_pins sysmon/S_AXI_LITE]] -force
}
foreach sp [list [get_bd_addr_spaces xdma_0/M_AXI] [get_bd_addr_spaces jtag_axi_1/Data]] {
  foreach d {0 1 2 3} {
    assign_bd_address -offset [format 0x%09X [expr {$d * $PORT_GIB << 30}]] -range ${PORT_GIB}G \
      -target_address_space $sp [get_bd_addr_segs M_AXI_DMA$d/Reg] -force
  }
}

validate_bd_design

foreach {cell want} {rst_core 0 rst_hbm 0} {
  set got [get_property CONFIG.C_EXT_RESET_HIGH [get_bd_cells $cell]]
  if {$got != $want} { error "$cell: C_EXT_RESET_HIGH is $got, expected $want" }
}
foreach p [concat {pcie_mgt pcie_refclk cmc_clk} $dmas $hosts $pairs $lites] {
  if {[get_bd_intf_ports $p] eq ""} { error "block design port $p missing: [get_bd_intf_ports]" }
}
foreach {k want} [list pf0_device_id 7028 pf0_class_code 120000 pf0_subsystem_id 4F54 \
                       pf0_revision_id 01 axisten_freq $XDMA_MHZ \
                       pl_link_cap_max_link_width X$PCIE_LANES axi_data_width ${AXI_BITS}_bit \
                       pcie_blk_locn PCIE4C_X1Y0] {
  set got [get_property CONFIG.$k [get_bd_cells xdma_0]]
  if {$got ne $want} { error "xdma_0: $k is $got, expected $want" }
}
foreach p $dmas {
  set w [get_property CONFIG.DATA_WIDTH [get_bd_intf_ports $p]]
  set id [get_property CONFIG.ID_WIDTH [get_bd_intf_ports $p]]
  if {$w != $AXI_BITS || $id != 0} { error "$p: $w bits, $id ID bits (expected $AXI_BITS, none)" }
}
foreach p $hosts {
  set w [get_property CONFIG.DATA_WIDTH [get_bd_intf_ports $p]]
  set id [get_property CONFIG.ID_WIDTH [get_bd_intf_ports $p]]
  if {$w != $AXI_BITS || $id != 0} { error "$p: $w bits, $id ID bits (expected $AXI_BITS, none)" }
}
# each port's 8 pseudo-channel segments at the fixed global addresses, both slaves
foreach si [concat $pairs $hosts] {
  set d [string index $si 7]
  set offs {}
  foreach s [get_bd_addr_segs -of_objects [get_bd_addr_spaces $si]] {
    lappend offs [expr {[get_property OFFSET $s] / 0x10000000}]
  }
  set want {}
  for {set k 0} {$k < 8} {incr k} { lappend want [expr {8 * $d + $k}] }
  if {[lsort -integer $offs] ne [lsort -integer $want]} {
    error "$si: its HBM segments at $offs, expected $want (256 MiB each of port $d)"
  }
}
puts "bd_wg_u50: S_AXI_P0..3_0/1 and S_AXI_H0..3 x 8 HBM pseudo-channels (256 MiB each, 8 GiB), M_AXI_DMA0..3 $AXI_BITS bits"
save_bd_design
