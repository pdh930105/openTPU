# The Alveo U50 WG build's floorplan (create_project_wg.tcl; docs/alveo_u50.md):
# unmanaged Tcl, read in implementation only and late, before alveo_u50_wg_top.tcl.
#
# The XCU50 has two SLRs: the HBM2 (all 32 pseudo-channels) and the PCIe block are in SLR0.
# The accelerator (u_sys/u_board: the slice, its adapter, the control block and the trace) and
# its bridges' core halves (u_sys/g_ch[j].u_br/u_cs, on the core clock beside the adapter) go to
# the other SLR, make_wg.py --slr's (WG_SLR in OUT/wg_params.tcl, default 1; the bridges' AXI
# halves, register slices and pairs stay with the placer beside the HBM ports, across the SLR
# crossing: RLY's pipelines). Measured at 100 MHz synthesis: u_sys 219,311 LUTs / 243,390 FF /
# 310 RAMB36 + 41 RAMB18 / 156 URAM / 1,504 DSPs, of which u_board is 182,531 LUTs and the eight
# core halves 15,856; u_bd (XDMA, HBM IP, four SmartConnects) 231,122 LUTs. An SLR of the XCU50 is
# about 436K LUTs (871,680 in the two), so SLR1's ~198K and SLR0's ~252K both fit.
# OTPU_WG_FP (environment): soft (the default: the pblock IS_SOFT, the placer may leave it where
# it must), hard, or none. wg_params.tcl: OTPU_WG_OUT's (run_vivado.sh: OUT), else the run
# directory's ../../ (OUT/otpu.runs/impl_1). No return here: in a read_xdc file it does not end
# the file.
#
# The MXU array's DSP columns, slice 0's: OTPU_WG_MXU_COLS0 (environment; run_vivado.sh
# WG_MXU_COLS0), DSP48E2 site columns ("3 4 5 ..." or "3,4,5"), puts the slice's MXU DSPs
# (u_slice/u_mxu's) in pblock_mxu0, those columns over the slice's SLR, nested in its pblock
# (soft or hard as it). Empty or unset (the default): the placer's.
set fp_mode [expr {[info exists ::env(OTPU_WG_FP)] && $::env(OTPU_WG_FP) ne "" ? $::env(OTPU_WG_FP) : "soft"}]
namespace eval ::otpu {}
set fp_par [expr {[info exists ::env(OTPU_WG_OUT)] && $::env(OTPU_WG_OUT) ne ""
                  ? "$::env(OTPU_WG_OUT)/wg_params.tcl" : [file normalize ../../wg_params.tcl]}]
set fp_slr ""
set fp_ns 1
if {![catch {open $fp_par} fh]} {
  set fp_txt [read $fh]
  close $fh
  regexp {set WG_SLR ([0-1])} $fp_txt -> fp_slr
  regexp {set WG_S ([12])} $fp_txt -> fp_ns
}
proc ::otpu::fp_miss {m} {
  puts "CRITICAL WARNING: \[alveo_u50_wg_floorplan.tcl\] $m"
  lappend ::otpu::fail "alveo_u50_wg_floorplan.tcl: $m"
}
# slice 0's MXU DSPs into pblock_mxu0 (OTPU_WG_MXU_COLS0's columns over SLR slr) under pblock
# parent; 1 when it made one or had none to make, 0 on a miss (recorded in ::otpu::fail)
proc ::otpu::fp_mxu {s slr parent mode} {
  set v OTPU_WG_MXU_COLS$s
  set cols [expr {[info exists ::env($v)] ? [regexp -all -inline {[0-9]+} $::env($v)] : {}}]
  if {![llength $cols]} { return 1 }
  set dsp [get_cells -quiet -hierarchical -filter "NAME =~ u_sys/u_board/u_slice/u_mxu/* && REF_NAME == DSP48E2"]
  set crs [get_clock_regions -quiet -of_objects [get_slrs -quiet SLR$slr]]
  set ranges {}
  set n 0
  set miss {}
  foreach c $cols {
    set ys {}
    foreach st [get_sites -quiet -of_objects $crs -filter "SITE_TYPE == DSP48E2 && NAME =~ DSP48E2_X${c}Y*"] {
      if {[regexp {Y([0-9]+)$} $st -> y]} { lappend ys $y }
    }
    if {![llength $ys]} { lappend miss $c; continue }
    set ys [lsort -integer $ys]
    lappend ranges DSP48E2_X${c}Y[lindex $ys 0]:DSP48E2_X${c}Y[lindex $ys end]
    incr n [llength $ys]
  }
  if {![llength $dsp] || [llength $miss] || $n < [llength $dsp]} {
    set m "$v '$::env($v)': [llength $dsp] MXU DSPs, columns without a DSP48E2 site in SLR$slr '$miss', $n sites"
    puts "CRITICAL WARNING: \[alveo_u50_wg_floorplan.tcl\] $m"
    lappend ::otpu::fail "alveo_u50_wg_floorplan.tcl: $m"
    return 0
  }
  set pb [create_pblock pblock_mxu$s]
  resize_pblock $pb -add $ranges
  set_property PARENT $parent $pb
  add_cells_to_pblock $pb $dsp
  if {$mode eq "soft"} { set_property IS_SOFT TRUE $pb }
  puts "alveo_u50_wg_floorplan.tcl: pblock_mxu$s: [llength $dsp] MXU DSPs on DSP48E2 columns $cols of SLR$slr ($n sites)"
  return 1
}
if {$fp_mode eq "none"} {
  puts "alveo_u50_wg_floorplan.tcl: no floorplan (OTPU_WG_FP none)"
  incr ::otpu::ok(alveo_u50_wg_floorplan)
} elseif {$fp_ns != 1} {
  ::otpu::fp_miss "WG_S $fp_ns: the Alveo U50 target is one slice (make_wg.py: no --plan)"
} else {
  set fp_cells [get_cells -quiet u_sys/u_board]
  set fp_cs [get_cells -quiet {u_sys/g_ch[*].u_br/u_cs}]
  if {[llength $fp_cells] != 1 || [llength $fp_cs] != 8} {
    ::otpu::fp_miss "u_sys/u_board [llength $fp_cells], bridge core halves [llength $fp_cs] (expected 1, 8): no floorplan"
  } elseif {$fp_slr eq ""} {
    ::otpu::fp_miss "no WG_SLR in $fp_par: no floorplan"
  } else {
    set pb [create_pblock pblock_slice]
    resize_pblock $pb -add SLR$fp_slr
    add_cells_to_pblock $pb [concat $fp_cells $fp_cs]
    if {$fp_mode eq "soft"} { set_property IS_SOFT TRUE $pb }
    puts "alveo_u50_wg_floorplan.tcl: pblock_slice in SLR$fp_slr ($fp_mode, $fp_par): u_sys/u_board and 8 bridge core halves"
    if {[::otpu::fp_mxu 0 $fp_slr $pb $fp_mode]} { incr ::otpu::ok(alveo_u50_wg_floorplan) }
  }
}
# the clock wizard's MMCM (core_clk, acc_clk, acc_clk2x, aclk, hbmref) at OTPU_WG_MMCM's site
# (environment; run_vivado.sh WG_MMCM); unset: the placer's. "none": the placer's too.
if {[info exists ::env(OTPU_WG_MMCM)] && $::env(OTPU_WG_MMCM) ne "" && $::env(OTPU_WG_MMCM) ne "none"} {
  set fp_mm $::env(OTPU_WG_MMCM)
  set mm [get_cells -quiet -hierarchical -filter {NAME =~ u_bd/otpu_bdw_i/clk_wiz_0/* && REF_NAME == MMCME4_ADV}]
  if {[llength $mm] != 1} {
    ::otpu::fp_miss "the clock wizard's MMCM: '$mm' (expected one)"
  } elseif {[catch {set_property LOC $fp_mm $mm} e]} {
    ::otpu::fp_miss "LOC $fp_mm on $mm: $e"
  } else {
    puts "alveo_u50_wg_floorplan.tcl: $mm at $fp_mm (OTPU_WG_MMCM)"
  }
}
