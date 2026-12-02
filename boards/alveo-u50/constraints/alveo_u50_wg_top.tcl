# Clock-domain crossings of the Alveo U50 WG top (otpu_fpga_top_bcu_wg, OTPU_WG_HBM) and of
# otpu_bcu_wg_sys outside the bridges' core halves (boards/bcu1525/constraints/otpu_hbm_ch.tcl,
# scoped to otpu_hbm_cs) and the MXU lanes' posted-beat staging (otpu_mxu_stage.tcl, scoped to
# otpu_mxu_stage). Unmanaged Tcl, read in implementation only and late
# (create_project_wg.tcl), on the synthesized netlist; not scoped.
# No clock pair is declared asynchronous (set_clock_groups or a false path between clocks would
# override the bridges' set_max_delay -datapath_only), each crossing here gets its own
# constraint, and a miss goes to ::otpu::fail: bcu1525_wg_check.tcl (opt_design's pre-hook)
# stops the run on it.
#
# The clocks (bd_wg_u50.tcl): core_clk (the governor, the gates), acc_clk and acc_clk2x (the
# accelerator's: core_clk's divide and twice it, from the same MMCM behind enables), aclk
# (300 MHz, the same MMCM: the bridges' AXI halves, the pairs), xdma_aclk (XDMA's 250 MHz) and
# the HBM's 100 MHz APB/reference clock (hbmref, the same MMCM). The HBM ports' AXI clocks are
# aclk; the SmartConnects cross xdma_aclk -> aclk themselves.
namespace eval ::otpu {}
proc ::otpu::wg_fail {msg} {
  puts "CRITICAL WARNING: \[alveo_u50_wg_top.tcl\] $msg"
  lappend ::otpu::fail "alveo_u50_wg_top.tcl: $msg"
}
proc ::otpu::wg_clk {name pin} {
  set c [get_clocks -quiet -of_objects [get_pins -quiet $pin]]
  if {[llength $c] != 1} { ::otpu::wg_fail "$name: clocks '$c' at $pin, expected one" }
  return $c
}
set c_core [::otpu::wg_clk core_clk {gov_rst_reg/C}]
set c_acc  [::otpu::wg_clk acc_clk {u_sys/u_board/cal_s1_reg[0]/C}]
set c_a    [::otpu::wg_clk aclk {u_sys/g_ars[0].s_reg[0]/C}]
set c_x    [::otpu::wg_clk xdma_aclk {xrst_reg/C}]
set t_core [get_property -quiet -min PERIOD $c_core]
set t_acc  [get_property -quiet -min PERIOD $c_acc]
set t_a    [get_property -quiet -min PERIOD $c_a]
set t_x    [get_property -quiet -min PERIOD $c_x]
puts "alveo_u50_wg_top.tcl: core $c_core $t_core ns, acc $c_acc $t_acc ns, aclk $c_a $t_a ns, xdma $c_x $t_x ns"

# a set of cells by pattern, each pattern finding some (an empty -from or -to is an error)
proc ::otpu::wg_cells {what pats} {
  set all {}
  foreach p $pats {
    set c [get_cells -quiet $p]
    if {![llength $c]} { ::otpu::wg_fail "$what: no cell $p" }
    set all [concat $all $c]
  }
  return [get_cells -quiet $all]
}

# ---------------------------------------------------------------- levels into two-flop synchronizers
# the HBM's APB-complete and DRAM over-temperature trips (hbmref) into their synchronizers
# (hbm_done_s / hbm_trip_s, core_clk): levels that change once at initialization, false paths
# into the first stage
set_false_path -to [::otpu::wg_cells hbm_done {hbm_done_s_reg[0]}]
set_false_path -to [::otpu::wg_cells hbm_trip {hbm_trip_s_reg[0]}]
# each port's live flag (core_clk) into its SmartConnect reset's synchronizer (g_dimm[d].sl,
# aclk) and, inverted, into its port reset's (u_sys/g_ars[d].s, aclk)
set_false_path -to [::otpu::wg_cells sc_rstn {g_dimm[*].sl_reg[0]}]
set_false_path -to [::otpu::wg_cells arst {u_sys/g_ars[*].s_reg[0]}]
# the DMA gates (core_clk) into their synchronizers (xdma_aclk): one xdma_aclk period
if {[llength $c_core] == 1 && [llength $c_x] == 1} {
  set_max_delay -datapath_only -from $c_core -to [::otpu::wg_cells "DMA gates" {xo1_reg[*] xd1_reg[*]}] $t_x
}

# ---------------------------------------------------------------- posted-beat counts into acc_clk
# Each bridge's p_cntg (otpu_hbm_cs p_g, a gray count from a register, aclk) into
# the slice's adapter's ASYNC_REG synchronizer (otpu_native_dram g_pc.pg1[j], acc_clk), or from
# the last of its otpu_xstg p_clk stages (NAT_XSTG_P) when there are some. A bus skew a channel.
# Brackets as ? in the names: get_cells takes [n] for a bus index.
set n_ch [llength [get_cells -quiet {u_sys/g_ch[*].u_br/u_cs}]]
if {$n_ch != 8} { ::otpu::wg_fail "$n_ch bridge core halves (8)" }
set n_pc 0
if {[llength $c_acc] == 1 && [llength $c_a] == 1} {
  for {set k 0} {$k < $n_ch} {incr k} {
    set j [expr {$k % 8}]
    set b "u_sys/u_board/"
    set d [get_cells -quiet "${b}u_mem/g_pc.pg1_reg?$j?\[*\]"]
    set g [get_cells -quiet "u_sys/g_ch?$k?.u_br/u_cs/p_g_reg\[*\]"]
    for {set i 0} {[llength [set gx [get_cells -quiet "${b}u_xs/g_pc?$j?.u_p/g_pipe.g_s?$i?.r_reg\[*\]"]]]} {incr i} {
      set g $gx
    }
    if {![llength $d] || [llength $g] != [llength $d]} {
      ::otpu::wg_fail "channel $k: [llength $g] p_g registers, [llength $d] synchronizer ones: its posted-beat count unconstrained"
      continue
    }
    set_max_delay -datapath_only -from $g -to $d $t_a
    set_bus_skew -from $g -to $d [expr {min($t_a, $t_acc)}]
    incr n_pc
  }
}
puts "alveo_u50_wg_top.tcl: posted-beat counts of $n_pc of $n_ch channels constrained"

# ---------------------------------------------------------------- the accelerator's clock pair
# OTPU_WG_CDG 1 (run_vivado.sh WG_CDG): CLOCK_DELAY_GROUP otpu_acc on acc_clk's and acc_clk2x's
# nets (the top's BUFGCE_DIV pair, u_acc_buf / u_acc2x_buf): the placer and the router balance the
# two trees' insertion delays (UG949). Off by default.
if {[info exists ::env(OTPU_WG_CDG)] && $::env(OTPU_WG_CDG) eq "1"} {
  set cn [get_nets -quiet -of_objects [get_pins -quiet {u_acc_buf/O u_acc2x_buf/O}]]
  if {[llength $cn] != 2} {
    ::otpu::wg_fail "CLOCK_DELAY_GROUP: acc_clk's and acc_clk2x's nets '$cn', expected two"
  } else {
    set_property CLOCK_DELAY_GROUP otpu_acc $cn
    puts "alveo_u50_wg_top.tcl: CLOCK_DELAY_GROUP otpu_acc on [join $cn] (OTPU_WG_CDG)"
  }
}

if {[llength $c_core] == 1 && [llength $c_acc] == 1 && [llength $c_a] == 1 && [llength $c_x] == 1
    && $n_pc == $n_ch && $n_ch == 8} {
  incr ::otpu::ok(alveo_u50_wg_top)
}
