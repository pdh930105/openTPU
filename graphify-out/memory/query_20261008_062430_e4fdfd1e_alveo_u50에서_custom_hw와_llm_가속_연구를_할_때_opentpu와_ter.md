---
type: "architecture"
date: "2026-10-08T06:24:30.306811+00:00"
question: "Alveo U50에서 custom HW와 LLM 가속 연구를 할 때 openTPU와 Terafly 중 어느 기반이 적합한가?"
contributor: "graphify"
outcome: "useful"
source_nodes: ["openTPU", "otpu_slice", "otpu_native_sys", "BoardBackend", "compiler.py", "otpu_top.sv"]
---

# Q: Alveo U50에서 custom HW와 LLM 가속 연구를 할 때 openTPU와 Terafly 중 어느 기반이 적합한가?

## Answer

openTPU는 SystemVerilog RTL, ISA, compiler, simulator, host stack을 함께 가진 완결된 custom accelerator 기반으로, 직접 RTL/마이크로아키텍처를 연구할 때 적합하다. 단, Kintex-7/DDR3 보드에서 Alveo U50으로 포팅해야 하며 memory adapter와 HBM channel mapping이 필요하다. Terafly는 Alveo U50LV + Vitis HLS + multi-FPGA dataflow/OPT-1.3B 실행을 대상으로 하므로 빠른 U50 성능 재현, HBM 및 다중 FPGA 연구의 출발점으로 적합하다. 사용자 목표가 custom HW + LLM인 만큼 RTL을 직접 만들려는 목적이면 openTPU를 주 기반으로, Terafly를 HBM/multi-FPGA 비교 기준으로 삼는 혼합 접근을 추천한다. 실제 목표가 Alveo에서 빠르게 baseline을 만드는 것이라면 Terafly부터 시작하는 선택이 현실적이다. U50은 8GB HBM을 32 pseudochannels로 제공한다.

## Outcome

- Signal: useful

## Source Nodes

- openTPU
- otpu_slice
- otpu_native_sys
- BoardBackend
- compiler.py
- otpu_top.sv