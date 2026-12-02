// Lint-only stand-in for the Vivado-generated wrapper of the WG build's block design
// (boards/bcu1525/vivado/bd_wg.tcl, or the Alveo U50's boards/alveo-u50/vivado/bd_wg_u50.tcl):
// the ports as the block design declares them, no behaviour. tests/test_bcuwg_build.py lints
// otpu_fpga_top_bcu_wg against it; Vivado builds with the real otpu_bdw_wrapper.v. The DMA masters
// (M_AXI_DMA<d>, sc_dma's) have no IDs and no burst / lock / cache / prot / qos / region signals
// (the top leaves their size signals unconnected: not listed); the slaves S_AXI_H<d> (no IDs) and
// S_AXI_P<d> (4 ID bits) take size and burst; addresses: M_AXI_DMA's 64 bits, the slaves'
// OTPU_WG_STUB_MAW (the MIGs' AxiAddressWidth: 33 on the BCU1525's 8 GB DIMMs, 34 on the Alveo
// U250's 16 GB ones, 33 on the U50's HBM).
//
// The DDR4 boards: each DIMM's MIG interface is OTPU_WG_ECC's (the U250's 72-bit ECC RDIMMs: 72
// data bits, 18 strobe pairs, par; one rank, so one clock pair, CKE, chip select and ODT) or else
// the BCU1525's single-rank x8 UDIMMs (one clock pair, chip select, CKE and ODT, DM); its pair
// reaches it through otpu_mig_hmux (M_AXI_H<d>, aclk).
//
// The Alveo U50 (OTPU_WG_HBM): no DDR4 pins, no MIG, no hmux; the card's 100 MHz CMC clock
// (cmc_clk_clk_p/n, the fabric clock: the PCIe reference feeds XDMA only) and the block design's
// HBM telemetry (hbm_done0/1, hbm_cattrip0/1, hbm_temp0/1) and its per-port reset (sc_rstn<d>).
// The pair's port (S_AXI_P<d>) and the host's (S_AXI_H<d>) go straight to sc_p<d>'s two slaves.
// acc_clk2x is the clock wizard's output unbuffered (the top makes acc_clk2x and acc_clk from it).
`ifndef OTPU_WG_STUB_MAW
`define OTPU_WG_STUB_MAW 33
`endif
module otpu_bdw_wrapper #(parameter int PCIE_LANES = 16, parameter int AXB = 512) (
  input  logic        pcie_refclk_clk_p, pcie_refclk_clk_n, pcie_perstn,
  input  logic [PCIE_LANES-1:0] pcie_mgt_rxp, pcie_mgt_rxn,
  output logic [PCIE_LANES-1:0] pcie_mgt_txp, pcie_mgt_txn,
  output logic        pcie_link_up, core_clk, core_rstn, acc_clk2x, aclk, xdma_aclk,
  output logic        xdma_aresetn, temp_alarm, ot_alarm,
`ifdef OTPU_WG_X2
  output logic        init_clk,
`endif
`ifdef OTPU_WG_HBM
  input  logic        cmc_clk_clk_p, cmc_clk_clk_n,
  output logic        hbm_done0, hbm_done1, hbm_cattrip0, hbm_cattrip1,
  output logic [6:0]  hbm_temp0, hbm_temp1,
  input  logic        sc_rstn0, sc_rstn1, sc_rstn2, sc_rstn3,
`endif
  output logic [9:0]  device_temp,
`define STUB_L(P) \
  output logic [31:0] P``_awaddr, P``_araddr, P``_wdata, \
  output logic [3:0]  P``_wstrb, \
  output logic        P``_awvalid, P``_wvalid, P``_bready, P``_arvalid, P``_rready, \
  input  logic        P``_awready, P``_wready, P``_bvalid, P``_arready, P``_rvalid, \
  input  logic [1:0]  P``_bresp, P``_rresp, \
  input  logic [31:0] P``_rdata
`define STUB_S(P, DW, IW) \
  input  logic [`OTPU_WG_STUB_MAW-1:0] P``_awaddr, P``_araddr, \
  input  logic [7:0]      P``_awlen, P``_arlen, \
  input  logic [2:0]      P``_awsize, P``_arsize, \
  input  logic [1:0]      P``_awburst, P``_arburst, \
  input  logic            P``_awvalid, P``_arvalid, P``_wvalid, P``_wlast, P``_bready, P``_rready, \
  input  logic [DW-1:0]   P``_wdata, \
  input  logic [DW/8-1:0] P``_wstrb, \
  output logic            P``_awready, P``_arready, P``_wready, P``_bvalid, P``_rvalid, P``_rlast, \
  output logic [1:0]      P``_bresp, P``_rresp, \
  output logic [DW-1:0]   P``_rdata
`ifdef OTPU_WG_HBM
// the HBM has no DDR4 pins (its I/O is inside the block design). Each port group D has its two
// channels' slaves (S_AXI_P<D>_0 and _1): AXI3, 512 bits, no IDs, 33-bit addresses, 4-bit lengths
`define STUB_DDR(D)
`define STUB_P3(P) \
  input  logic [`OTPU_WG_STUB_MAW-1:0] P``_awaddr, P``_araddr, \
  input  logic [3:0]      P``_awlen, P``_arlen, \
  input  logic [2:0]      P``_awsize, P``_arsize, \
  input  logic [1:0]      P``_awburst, P``_arburst, \
  input  logic            P``_awvalid, P``_arvalid, P``_wvalid, P``_wlast, P``_bready, P``_rready, \
  input  logic [511:0]    P``_wdata, \
  input  logic [63:0]     P``_wstrb, \
  output logic            P``_awready, P``_arready, P``_wready, P``_bvalid, P``_rvalid, P``_rlast, \
  output logic [1:0]      P``_bresp, P``_rresp, \
  output logic [511:0]    P``_rdata
`define STUB_D(D) \
  output logic [63:0]  M_AXI_DMA``D``_awaddr, M_AXI_DMA``D``_araddr, \
  output logic [7:0]   M_AXI_DMA``D``_awlen, M_AXI_DMA``D``_arlen, \
  output logic         M_AXI_DMA``D``_awvalid, M_AXI_DMA``D``_arvalid, M_AXI_DMA``D``_wvalid, \
  output logic         M_AXI_DMA``D``_wlast, M_AXI_DMA``D``_bready, M_AXI_DMA``D``_rready, \
  output logic [AXB-1:0]   M_AXI_DMA``D``_wdata, \
  output logic [AXB/8-1:0] M_AXI_DMA``D``_wstrb, \
  input  logic         M_AXI_DMA``D``_awready, M_AXI_DMA``D``_arready, M_AXI_DMA``D``_wready, \
  input  logic         M_AXI_DMA``D``_bvalid, M_AXI_DMA``D``_rvalid, M_AXI_DMA``D``_rlast, \
  input  logic [1:0]   M_AXI_DMA``D``_bresp, M_AXI_DMA``D``_rresp, \
  input  logic [AXB-1:0]   M_AXI_DMA``D``_rdata, \
  `STUB_S(S_AXI_H``D, AXB, 0), \
  `STUB_P3(S_AXI_P``D``_0), \
  `STUB_P3(S_AXI_P``D``_1)
`else
`ifdef OTPU_WG_ECC
// the MIG's RDIMM ports (72 data bits, 18 strobe pairs, par; one rank: CS_WIDTH, CKE_WIDTH and
// ODT_WIDTH 1, DataMask NONE, so ck_t/c, cke, cs_n and odt are one bit each, as the U250's probe)
`define STUB_DDR(D) \
  input  logic        c300_``D``_clk_p, c300_``D``_clk_n, \
  output logic [16:0] ddr4_c``D``_adr, \
  output logic [1:0]  ddr4_c``D``_ba, ddr4_c``D``_bg, \
  output logic        ddr4_c``D``_act_n, ddr4_c``D``_reset_n, \
  output logic [0:0]  ddr4_c``D``_ck_t, ddr4_c``D``_ck_c, ddr4_c``D``_cke, ddr4_c``D``_odt, \
  output logic [0:0]  ddr4_c``D``_cs_n, \
  output logic        ddr4_c``D``_par, \
  inout  wire  [71:0] ddr4_c``D``_dq, \
  inout  wire  [17:0] ddr4_c``D``_dqs_t, ddr4_c``D``_dqs_c
`else
`define STUB_DDR(D) \
  input  logic        c300_``D``_clk_p, c300_``D``_clk_n, \
  output logic [16:0] ddr4_c``D``_adr, \
  output logic [1:0]  ddr4_c``D``_ba, ddr4_c``D``_bg, \
  output logic        ddr4_c``D``_act_n, ddr4_c``D``_reset_n, \
  output logic [0:0]  ddr4_c``D``_ck_t, ddr4_c``D``_ck_c, ddr4_c``D``_cke, ddr4_c``D``_cs_n, \
  output logic [0:0]  ddr4_c``D``_odt, \
  inout  wire  [7:0]  ddr4_c``D``_dm_n, ddr4_c``D``_dqs_t, ddr4_c``D``_dqs_c, \
  inout  wire  [63:0] ddr4_c``D``_dq
`endif
`define STUB_D(D) \
  `STUB_DDR(D), \
  input  logic        mig_rst``D, sc_rstn``D, \
  output logic        calib``D, \
  output logic [63:0]  M_AXI_DMA``D``_awaddr, M_AXI_DMA``D``_araddr, \
  output logic [7:0]   M_AXI_DMA``D``_awlen, M_AXI_DMA``D``_arlen, \
  output logic         M_AXI_DMA``D``_awvalid, M_AXI_DMA``D``_arvalid, M_AXI_DMA``D``_wvalid, \
  output logic         M_AXI_DMA``D``_wlast, M_AXI_DMA``D``_bready, M_AXI_DMA``D``_rready, \
  output logic [AXB-1:0]   M_AXI_DMA``D``_wdata, \
  output logic [AXB/8-1:0] M_AXI_DMA``D``_wstrb, \
  input  logic         M_AXI_DMA``D``_awready, M_AXI_DMA``D``_arready, M_AXI_DMA``D``_wready, \
  input  logic         M_AXI_DMA``D``_bvalid, M_AXI_DMA``D``_rvalid, M_AXI_DMA``D``_rlast, \
  input  logic [1:0]   M_AXI_DMA``D``_bresp, M_AXI_DMA``D``_rresp, \
  input  logic [AXB-1:0]   M_AXI_DMA``D``_rdata, \
  output logic [`OTPU_WG_STUB_MAW-1:0] M_AXI_H``D``_awaddr, M_AXI_H``D``_araddr, \
  output logic [7:0]   M_AXI_H``D``_awlen, M_AXI_H``D``_arlen, \
  output logic         M_AXI_H``D``_awvalid, M_AXI_H``D``_arvalid, M_AXI_H``D``_wvalid, \
  output logic         M_AXI_H``D``_wlast, M_AXI_H``D``_bready, M_AXI_H``D``_rready, \
  output logic [511:0] M_AXI_H``D``_wdata, \
  output logic [63:0]  M_AXI_H``D``_wstrb, \
  input  logic         M_AXI_H``D``_awready, M_AXI_H``D``_arready, M_AXI_H``D``_wready, \
  input  logic         M_AXI_H``D``_bvalid, M_AXI_H``D``_rvalid, M_AXI_H``D``_rlast, \
  input  logic [1:0]   M_AXI_H``D``_bresp, M_AXI_H``D``_rresp, \
  input  logic [511:0] M_AXI_H``D``_rdata, \
  `STUB_S(S_AXI_H``D, AXB, 0), \
  `STUB_S(S_AXI_P``D, 512, 4), \
  input  logic [3:0]  S_AXI_P``D``_awid, S_AXI_P``D``_arid, \
  output logic [3:0]  S_AXI_P``D``_bid, S_AXI_P``D``_rid
`endif
  `STUB_L(M_AXI_CTL),
  `STUB_L(M_AXI_BMC),
  `STUB_L(M_AXI_GOV),
  `STUB_D(0),
  `STUB_D(1),
  `STUB_D(2),
  `STUB_D(3)
);
`undef STUB_L
`undef STUB_S
`undef STUB_DDR
`undef STUB_D
endmodule
