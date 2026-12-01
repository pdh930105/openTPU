# The Alveo U250 WG build's floorplan (create_project_wg.tcl; docs/alveo_u250.md):
# unmanaged Tcl, read in implementation only and late, before alveo_u250_wg_top.tcl.
#
# The VU13P's four SLRs hold one DIMM each: C0 in SLR0 (its 300 MHz clock AY37 there), C1 in SLR1
# (AW20, the clock wizard's source, beside the PCIe block's GTY_COMMON at AM11), C2 in SLR2 (F32)
# and C3 in SLR3 (J16). The accelerator (u_sys/u_board: the slice, its adapter, the control block
# and the trace) and its bridges' core halves (u_sys/g_ch[j].u_br/u_cs, on the core clock beside
# the adapter) go to one SLR, make_wg.py --slr's (WG_SLR in OUT/wg_params.tcl, from which its RLY
# follows; the default SLR2, the middle: two SLRs to C0, one to C1 and C3, none to C2). One WG
# slice out of context is 141K LUTs, 299 block RAMs, 156 UltraRAMs and 1,438 DSPs; an SLR of the
# VU13P is about 400K LUTs, so the slice, the control block and SLR2's MIG fit beside each other.
# The bridges' AXI halves, register slices and pairs stay with the placer, beside their MIGs
# (across the SLR crossings: RLY's pipelines). XDMA's hard block and its SmartConnect stay where
# the placer puts them, as on the BCU1525's one-slice build.
# OTPU_WG_FP (environment): soft (the default: the pblock IS_SOFT, the placer may leave it where it
# must), hard, or none. wg_params.tcl: OTPU_WG_OUT's (run_vivado.sh: OUT), else the run directory's
# ../../ (OUT/otpu.runs/impl_1). No return here: in a read_xdc file it does not end the file.
#
# The MXU array's DSP columns, slice s's: OTPU_WG_MXU_COLS<s> (environment; run_vivado.sh
# WG_MXU_COLS<s>), DSP48E2 site columns ("3 4 5 ..." or "3,4,5"), puts the slice's MXU DSPs
# (u_slice/u_mxu's) in pblock_mxu<s>, those columns over the slice's SLR, nested in its pblock
# (soft or hard as it): the array kept away from the DIMM PHYs' I/O columns of its die. Empty or
# unset (the default): the placer's. A column with no DSP site in the SLR, fewer sites than DSPs,
# or no MXU DSP stops the run (::otpu::fail).
set fp_mode [expr {[info exists ::env(OTPU_WG_FP)] && $::env(OTPU_WG_FP) ne "" ? $::env(OTPU_WG_FP) : "soft"}]
namespace eval ::otpu {}
set fp_par [expr {[info exists ::env(OTPU_WG_OUT)] && $::env(OTPU_WG_OUT) ne ""
                  ? "$::env(OTPU_WG_OUT)/wg_params.tcl" : [file normalize ../../wg_params.tcl]}]
set fp_slr ""
set fp_ns 1
set fp_slrs {}
if {![catch {open $fp_par} fh]} {
  set fp_txt [read $fh]
  close $fh
  regexp {set WG_SLR ([0-3])} $fp_txt -> fp_slr
  regexp {set WG_S ([12])} $fp_txt -> fp_ns
  regexp {set WG_SLRS \[list ([0-3 ]+)\]} $fp_txt -> fp_slrs
}
proc ::otpu::fp_miss {m} {
  puts "CRITICAL WARNING: \[alveo_u250_wg_floorplan.tcl\] $m"
  lappend ::otpu::fail "alveo_u250_wg_floorplan.tcl: $m"
}
# slice s's MXU DSPs into pblock_mxu<s> (OTPU_WG_MXU_COLS<s>'s columns over SLR slr) under pblock
# parent; 1 when it made one or had none to make, 0 on a miss (recorded in ::otpu::fail)
proc ::otpu::fp_mxu {s slr parent mode} {
  set v OTPU_WG_MXU_COLS$s
  set cols [expr {[info exists ::env($v)] ? [regexp -all -inline {[0-9]+} $::env($v)] : {}}]
  if {![llength $cols]} { return 1 }
  set pre [expr {$s == 0 ? "u_sys/u_board/" : "u_sys/u_board/g_slice?$s?."}]
  set dsp [get_cells -quiet -hierarchical -filter "NAME =~ ${pre}u_slice/u_mxu/* && REF_NAME == DSP48E2"]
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
    puts "CRITICAL WARNING: \[alveo_u250_wg_floorplan.tcl\] $m"
    lappend ::otpu::fail "alveo_u250_wg_floorplan.tcl: $m"
    return 0
  }
  set pb [create_pblock pblock_mxu$s]
  resize_pblock $pb -add $ranges
  set_property PARENT $parent $pb
  add_cells_to_pblock $pb $dsp
  if {$mode eq "soft"} { set_property IS_SOFT TRUE $pb }
  puts "alveo_u250_wg_floorplan.tcl: pblock_mxu$s: [llength $dsp] MXU DSPs on DSP48E2 columns $cols of SLR$slr ($n sites)"
  return 1
}
if {$fp_mode eq "none"} {
  puts "alveo_u250_wg_floorplan.tcl: no floorplan (OTPU_WG_FP none)"
  incr ::otpu::ok(alveo_u250_wg_floorplan)
} elseif {$fp_ns != 1} {
  ::otpu::fp_miss "WG_S $fp_ns: the Alveo U250 target is one slice (make_wg.py: no --plan)"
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
    puts "alveo_u250_wg_floorplan.tcl: pblock_slice in SLR$fp_slr ($fp_mode, $fp_par): u_sys/u_board and 8 bridge core halves"
    if {[::otpu::fp_mxu 0 $fp_slr $pb $fp_mode]} { incr ::otpu::ok(alveo_u250_wg_floorplan) }
  }
}
# the clock wizard's MMCM (core_clk, acc_clk, acc_clk2x, aclk) at OTPU_WG_MMCM's site (environment;
# run_vivado.sh WG_MMCM); unset: the placer's, as the BCU1525's one-slice build (core_clk at 100 MHz
# has 10 ns, a few ns of backbone skew do not decide it). "none": the placer's too.
if {[info exists ::env(OTPU_WG_MMCM)] && $::env(OTPU_WG_MMCM) ne "" && $::env(OTPU_WG_MMCM) ne "none"} {
  set fp_mm $::env(OTPU_WG_MMCM)
  set mm [get_cells -quiet -hierarchical -filter {NAME =~ u_bd/otpu_bdw_i/clk_wiz_0/* && REF_NAME == MMCME4_ADV}]
  if {[llength $mm] != 1} {
    ::otpu::fp_miss "the clock wizard's MMCM: '$mm' (expected one)"
  } elseif {[catch {set_property LOC $fp_mm $mm} e]} {
    ::otpu::fp_miss "LOC $fp_mm on $mm: $e"
  } else {
    puts "alveo_u250_wg_floorplan.tcl: $mm at $fp_mm (OTPU_WG_MMCM)"
  }
}
