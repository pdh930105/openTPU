---
type: "query"
date: "2026-10-08T04:21:55.677921+00:00"
question: "TPU의 구조 중 MXU는 systolic array야?"
contributor: "graphify"
source_nodes: ["2D Systolic MXU", "MXU Width Study"]
---

# Q: TPU의 구조 중 MXU는 systolic array야?

## Answer

그래프에 따르면 예. 저장소에 “2D Systolic MXU”라는 MXU 설계 문서가 있고, 이는 MXU Width Study와 연결되어 있습니다. 근거 위치: docs/mxu_systolic.md. 그래프는 설계 문서의 구조를 확인하지만, 이 질의 결과만으로 현재 RTL 구현 세부사항까지 검증하지는 않습니다. Expanded from original query via graph vocabulary: [mxu, systolic, array, matmul, tile, multiply].

## Source Nodes

- 2D Systolic MXU
- MXU Width Study