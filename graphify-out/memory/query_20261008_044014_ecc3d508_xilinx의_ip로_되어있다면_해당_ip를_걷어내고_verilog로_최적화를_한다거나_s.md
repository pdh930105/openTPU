---
type: "query"
date: "2026-10-08T04:40:14.094654+00:00"
question: "xilinx의 IP로 되어있다면 해당 IP를 걷어내고 verilog로 최적화를 한다거나 synopsis design complier로 디자인한다던가 하는 방법이 가능해? 내가 전체적으로 원하는 것은 가속기 unit 만 custom HW로 만드는 구조를 원해"
contributor: "graphify"
source_nodes: ["otpu_slice", "otpu_native_sys", "otpu_pe", "otpu_colend", "TMEM", "DSP48E1", "Xilinx7SeriesPlatform"]
---

# Q: xilinx의 IP로 되어있다면 해당 IP를 걷어내고 verilog로 최적화를 한다거나 synopsis design complier로 디자인한다던가 하는 방법이 가능해? 내가 전체적으로 원하는 것은 가속기 unit 만 custom HW로 만드는 구조를 원해

## Answer

가능하다. 현재 rtl/top/otpu_slice.sv 주석상 accelerator unit의 DRAM은 slice 바깥에 있고 board wrappers가 교체할 수 있으므로, otpu_slice와 MXU/VPU/DMA/Sequencer/TMEM 등을 custom accelerator core 경계로 두고 Xilinx 보드 wrapper를 제외하는 것이 적절하다. 단, MXU_IMPL=2는 SYNTHESIS에서 DSP48E1 primitive를 직접 쓰므로 ASIC/DC 경로에서는 backend wrapper로 분리해 generic multiply-accumulate RTL 또는 target macro로 대체해야 한다. TMEM과 ACT RAM도 논리 포트 및 read-first/latency 의미를 유지하면서 ASIC SRAM macro로 매핑해야 한다. otpu_native_sys/otpu_fpga_top_ld 및 Vivado clk_wiz/XDMA/DDR integration은 platform shell에 남기거나 별도 SoC/ASIC 인터페이스로 바꾼다. Synopsys Design Compiler는 ASIC standard-cell synthesis용이므로 Liberty cell/memory libraries와 SDC가 필요하고 Xilinx FPGA bitstream flow를 대체하지 않는다. 따라서 accelerator core만 custom HW로 만드는 방향은 가능하며, 그대로 가져가는 것보다 backend/platform 경계를 만들어 이식하는 것이 맞다.

## Source Nodes

- otpu_slice
- otpu_native_sys
- otpu_pe
- otpu_colend
- TMEM
- DSP48E1
- Xilinx7SeriesPlatform