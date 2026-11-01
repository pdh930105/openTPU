---
type: "query"
date: "2026-10-08T04:46:27.533827+00:00"
question: "systolic array를 위와 같이 만든 이유가 무엇이라고 설명하고 있어?"
contributor: "graphify"
source_nodes: ["2D Systolic MXU", "MXU Width Study", "MXU DSP packing and post-adder"]
---

# Q: systolic array를 위와 같이 만든 이유가 무엇이라고 설명하고 있어?

## Answer

docs/mxu_systolic.md는 주된 동기를 MCOLS를 8까지 확장(4와 12도 build 가능)할 때 기존 weight broadcast fan-out과 fabric adder tree의 route/timing 병목을 피하는 것으로 설명한다. IMPL=2에서는 weight chunk를 decode 후 이웃 column으로 한 hop씩 전달해 fanout을 MCOLS가 아닌 2로 낮추고, partial sums를 DSP48E1 PCIN/PCOUT cascade에서 계산해 fabric adder tree를 줄인다. 비트 정확도는 ISA simulator와 동일하게 유지하고 decode throughput 감소도 없어야 한다. 비용은 DSP/FF 증가와 긴 파이프라인: MCOLS4에서 23 cycles, 8에서 27 cycles 대 tree 7; 문서는 이를 command overlap으로 감춘다. 다만 OOC table의 MCOLS4 fmax는 tree 153.5 MHz, systolic DSP48E1 152.5 MHz이므로 systolic이 작은 구성의 fmax를 무조건 올리는 것은 아니다. 설계 목적은 route scalability/wider array다.

## Source Nodes

- 2D Systolic MXU
- MXU Width Study
- MXU DSP packing and post-adder