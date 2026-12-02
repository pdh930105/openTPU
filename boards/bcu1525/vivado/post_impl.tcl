# The reports, SUMMARY.txt, the bitstream and the flash image of an implemented design (open):
# build.tcl's (after open_run impl_1) and impl_resume.tcl's. Needs $out (the build's OUT_DIR).
report_timing_summary -max_paths 50 -report_unconstrained -warn_on_violation \
  -file $out/reports/timing_summary.rpt
report_timing -max_paths 30 -sort_by group -nworst 1 -file $out/reports/timing_worst.rpt
report_design_analysis -congestion -file $out/reports/congestion.rpt
report_clock_interaction -file $out/reports/clock_interaction.rpt
report_cdc -details -file $out/reports/cdc.rpt
report_utilization -file $out/reports/util.rpt
report_utilization -slr -file $out/reports/util_slr.rpt
report_utilization -hierarchical -hierarchical_depth 5 -file $out/reports/util_hier.rpt
report_drc -file $out/reports/drc.rpt
report_methodology -file $out/reports/methodology.rpt
report_power -hierarchical_depth 12 -file $out/reports/power.rpt
report_io -file $out/reports/io.rpt
# the pulse-width skew checks (the MIG PHYs' Min / Max Skew, pulse_skew.tcl): reports/pulse_skew.rpt,
# the failing ones' count and worst in SUMMARY.txt
if {[catch {report_pulse_width -min_skew -max_skew -significant_digits 3 \
               -file $out/reports/pulse_skew.rpt} e]} {
  puts "post_impl.tcl: report_pulse_width -min_skew -max_skew: $e; -all instead"
  report_pulse_width -all -significant_digits 3 -file $out/reports/pulse_skew.rpt
}
source $here/pulse_skew.tcl
lassign [::otpu::pulse_skew $out/reports/pulse_skew.rpt] skew_n skew_ws skew_wl

set fh [open $out/reports/SUMMARY.txt w]
set wns [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup] 0]]
set whs [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -hold] 0]]
puts $fh "WNS $wns ns   WHS $whs ns"
puts $fh [expr {$skew_n ? "pulse-width skew checks failing: $skew_n, worst $skew_wl" \
                         : "pulse-width skew checks failing: 0"}]
foreach clk [get_clocks] {
  set p [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup -to $clk] 0]
  if {$p ne ""} {
    set period [get_property PERIOD $clk]
    set slack [get_property SLACK $p]
    set fmax [expr {$slack eq "" ? "n/a" : [format %.1f [expr {1000.0 / ($period - $slack)}]]}]
    puts $fh [format "%-40s period %7.3f ns  slack %8s ns  fmax %s MHz" $clk $period $slack $fmax]
  }
}
close $fh
puts [exec cat $out/reports/SUMMARY.txt]

# x2 is a functional development image: hold >= 0 and setup >= OTPU_X2_WNS_MIN (default 0) before a
# bitstream is emitted. Run its netlist/placement checks here too: a partial implementation is not a qual.
if {[llength [get_cells -quiet u_link]]} { source $here/../x2/post_x2.tcl }

write_bitstream -force $out/otpu.bit
if {[llength [get_debug_cores -quiet]]} { write_debug_probes -force $out/otpu.ltx }
# the configuration flash: Micron MT25QU01G, 1 Gb (128 MB), SPI x4 (UG1268), the BCU1525's. The
# Alveo U250's is a 1 Gb QSPI device behind the shell's axi_quad_spi (XRT's xbmgmt program --image
# writes it; docs/alveo_u250.md "Programming"): the same 128 MB, SPI x4, so its MCS comes out too.
# WG_MCS_ADDR (wg_params.tcl) is where the shell bitstream starts: 0 on the BCU1525, 0x01002000 on
# the U250, behind the write-protected golden (XRT writes the guard and the shell there).
#
# OTPU_NO_MCS=1 (the Alveo U50's run_vivado.sh sets it): only the .bit. The U50 image is a full
# custom base image, and the card's flash layout there -- part, size, bus width and the base
# image's address -- has not been read from the card (no JTAG, nothing written yet), so an .mcs
# would be a guess that could overwrite something on the card. docs/alveo_u50.md section 7.
if {[info exists ::env(OTPU_NO_MCS)] && $::env(OTPU_NO_MCS) eq "1"} {
  puts "post_impl.tcl: OTPU_NO_MCS=1: the bitstream only ($out/otpu.bit), no $out/otpu.mcs"
} else {
  # the same reason: on the U50, make_wg.py's WG_MCS_ADDR is the U250's number, not a fact about
  # this card, so only an address given explicitly may be used there
  if {[string match *xcu50* [get_property PART [current_design]]]
      && ![info exists ::env(OTPU_MCS_ADDR)]} {
    error "post_impl.tcl: the Alveo U50's flash layout is unread (docs/alveo_u50.md section 7): set OTPU_NO_MCS=1, or give the address explicitly in OTPU_MCS_ADDR"
  }
  set mcs_addr ""
  if {[info exists ::env(OTPU_MCS_ADDR)]} {
    set mcs_addr $::env(OTPU_MCS_ADDR)
  } elseif {[file exists $out/wg_params.tcl]} {
    set fh [open $out/wg_params.tcl]; set wg_txt [read $fh]; close $fh
    if {![regexp {set WG_MCS_ADDR (0x[0-9A-Fa-f]+)} $wg_txt -> mcs_addr]} {
      # never fall back to 0 here: on the U250 that is the write-protected golden's slot, and
      # writing the image there would destroy the recovery image
      error "post_impl.tcl: $out/wg_params.tcl has no WG_MCS_ADDR (run make_wg.py again)"
    }
  }
  if {$mcs_addr eq ""} {
    # an output from before WG_MCS_ADDR: only the BCU1525's image goes at 0
    if {[string match *xcu250* [get_property PART [current_design]]]} {
      error "post_impl.tcl: no WG_MCS_ADDR and the U250's golden sits at 0 (run make_wg.py again)"
    }
    set mcs_addr 0x0
  }
  write_cfgmem -force -format mcs -size 128 -interface SPIx4 -loadbit "up $mcs_addr $out/otpu.bit" $out/otpu.mcs
}
puts "bitstream: $out/otpu.bit"
if {$wns < 0} { puts "WARNING: timing not met (WNS $wns ns) -- see reports/timing_summary.rpt" }
