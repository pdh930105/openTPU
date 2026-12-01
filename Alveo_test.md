# Alveo U250: 모델별 prefill / decode 측정 (100 MHz · 150 MHz)

2026-12-01, Alveo U250 (`xcu250-figd2104-2L-e`) 한 장에서 openTPU로 실제 가중치를 돌린 결과.

> **결과는 코어 클럭 100 MHz인 개발 이미지와 150 MHz 이미지 두 가지다.** 두 이미지는 같은
> `alveo250` 소스 트리(커밋 `3d49a851`; 100 MHz 이미지는 커밋 전 빌드라 build id가 `d84db557`)와
> 같은 `CFG_HASH 47e119c7`이라 프로그램/이미지 캐시를 그대로 쓴다.
> 두 이미지 모두 JTAG로 로드했고(플래시 불변), 64 GiB 전체 메모리 맵은 100 MHz 새 이미지에서
> scrub + 0/4 GiB 태그로 검증했다(150 MHz 이미지는 같은 bd/세그먼트 수정으로 빌드).
> 원본 `README.md`(생산 카드)와의 구조 차이는 "원본 README.md(생산 카드)와의 비교" 절에 있다.

## 환경

| 항목 | 100 MHz 이미지 | 150 MHz 이미지 |
|---|---|---|
| 빌드 | `build/vivado_alveo_u250_wg`, build `d84db557` | `build/vivado_alveo_u250_wg_150`, build `3d49a851` |
| `CFG_HASH` | `47e119c7` | `47e119c7` (같음) |
| 타이밍 | WNS +0.006 / WHS +0.009 ns | WNS +0.028 / WHS +0.009 ns |
| 측정 시각 | 12-01 15:45 ~ 17:06 (150 MHz 빌드와 병행) | 12-01 17:50 ~ 17:53 (단독) |

| 항목 | 값 |
|---|---|
| 카드 | Alveo U250, 4 × 16 GB DDR4-2400 ECC RDIMM (72-bit), 페이로드 피크 **76.8 GB/s** (ECC 비트 포함 버스 86.4 GB/s) |
| 설정 | S=1, WG 8, 8 가상 채널 (2/DIMM), 채널당 8 GiB = 64 GiB, SLR2에 slice |
| 호스트 | PCIe Gen3 x16, XDMA, `sudo` (레지스터 파일 root 전용) |
| 도구 | `tools/qual/perf.py` — 512-token 프롬프트(austen 1장), greedy 64 토큰, 호스트 argmax 루프 |

재현:

```bash
cd /home/pdh/openTPU
sudo -E env PYTHONPATH=$PWD OTPU_TARGET=alveo-u250 \
  OTPU_DSTEP=1 OTPU_STREAM=1 OTPU_SEQ_WC=1 \
  /usr/anaconda3/bin/python tools/qual/perf.py lfm2 int8 int8 --prompt 512 --tokens 64
```

## 결과 (device tok/s)

`device`는 카드의 사이클 카운터 기준, `wall`은 호스트 왕복을 포함한 시간이다.
prefill의 wall은 컴파일 시간을 포함하고, decode의 wall은 `perf.py`의 호스트 argmax 루프
기준(스트리밍/카드 루프가 아님)이라 표에 싣지 않았다.

"토큰당 바이트"는 카드 이미지의 **가중치 영역** 크기다(`spec.image(...).nbytes`에서 KV 캐시와
I/O 버퍼를 뺀 값, 1000 단위 MB). decode는 토큰마다 이 가중치를 한 번씩 읽는다.
"유효 대역폭"은 이 바이트를 150 MHz의 device 시간으로 나눈 값이고, 괄호는 76.8 GB/s 대비다.

| 모델 | 가중치 | 토큰당 바이트 | Prefill 100 | Prefill 150 | Decode 100 | Decode 150 | 150 MHz 유효 대역폭 |
|:--|:--|--:|--:|--:|--:|--:|--:|
| LFM2.5-230M | int8 / head int8 | 233.3 MB | 440.9 | **654.3** | 227.5 | **244.1** | 56.9 GB/s (74 %) |
| LFM2.5-230M | fp4 / head int8 | 155.5 MB | 612.4 | **901.9** | 287.0 | **326.2** | 50.7 GB/s (66 %) |
| LFM2.5-230M | fp4 / head fp4 | 123.6 MB | 612.8 | **902.6** | 327.9 | **380.1** | 46.9 GB/s (61 %) |
| Qwen3-0.6B | int8 | 604.0 MB | 144.2 | **206.8** | 77.9 | **85.8** | 51.8 GB/s (68 %) |
| Qwen3-0.6B | fp4 / head int8 | 394.4 MB | 183.8 | **261.1** | 98.3 | **114.2** | 45.0 GB/s (59 %) |
| Qwen3.5-0.8B | int8 | 764.6 MB | 119.7 | **174.7** | 68.6 | **71.5** | 54.6 GB/s (71 %) |
| Qwen3.5-0.8B | fp4 / head int8 | 526.8 MB | 142.2 | **208.1** | 76.6 | **90.3** | 47.5 GB/s (62 %) |
| LFM2-2.6B | int8 | 2597.6 MB | 38.9 | **58.3** | 25.3 | **25.7** | 66.6 GB/s (87 %) |
| LFM2-2.6B | fp4 / head int8 | 1437.0 MB | 70.7 | **106.0** | 42.2 | **43.1** | 61.9 GB/s (81 %) |
| Qwen3.5-2B | int8 | 1904.1 MB | 64.0 | **94.6** | 32.7 | **33.1** | 63.1 GB/s (82 %) |
| Qwen3.5-2B | fp4 / head int8 | 1249.2 MB | 93.9 | **137.5** | 45.8 | **46.7** | 58.3 GB/s (76 %) |

`MXU_STARVE` 1–5 %, `DRAM_WAIT` 0–4 % — 배열은 거의 놓치지 않고, DRAM 대기 카운터도 낮다.
그런데 유효 대역폭은 모델 크기에 따라 **45–67 GB/s (피크의 59–87 %)** 로 갈린다:

- 2B급 int8은 82–87 %로 피크에 가깝고, 같은 모델의 fp4는 76–81 %다. 토큰당 가중치가 커서
  고정 비용이 묻히고, DRAM이 실제로 상한이다.
- 0.23–0.8B급은 59–74 %다. 가중치 스트림 시간에 비해 토큰당 고정 비용(attention, norm,
  양자화, 샘플링, 커널 시작/끝)이 커서다. 100 MHz 표의 같은 LFM2 계열 두 점으로 맞추면 대략
  `t = 가중치/67 GB/s + 0.9 ms`, Qwen3.5 계열은 `t = 가중치/71 GB/s + 3.8 ms`가 된다.

즉 **큰 모델의 decode는 이미 U250의 DRAM 페이로드 피크에 붙어 있고**, 남은 손실은 작은
모델의 고정 비용과 DRAM 효율(리프레시, 턴어라운드)이다. MXU의 가중치 포트(port W)는
150 MHz에서 1 KiB/cycle = 153.6 GB/s로 DRAM 피크의 2배이므로, 이 이미지에서는 배열이 decode의
상한이 아니다(원본 생산 카드와 다른 점 — 아래 비교 절).

짧은 컨텍스트(28 토큰)에서 `otpu-chat`으로 잰 LFM2.5-230M int8은 100 MHz에서 decode
**251 tok/s (device) / 195 tok/s (wall)**, 0.40 Mcycles/token, TTFT 0.09 s였다. 512-token
컨텍스트의 0.440 Mcycles(100 MHz)와 비교하면 attention/KV가 약 0.04 Mcycles/token을 더한다.
표의 device 사이클은 클럭에 비례하므로(같은 시간이면 150 MHz가 1.5× 사이클) **클럭 간
비교는 tok/s로 하고 사이클은 비교하지 않는다.**

## 클럭 100 → 150 MHz에서 무엇이 변했나

| 모델 | 가중치 | Prefill 배수 | Decode 배수 |
|:--|:--|--:|--:|
| LFM2.5-230M | int8 | 1.48× | 1.07× |
| LFM2.5-230M | fp4 / int8 | 1.47× | 1.14× |
| LFM2.5-230M | fp4 / fp4 | 1.47× | 1.16× |
| Qwen3-0.6B | int8 | 1.43× | 1.10× |
| Qwen3-0.6B | fp4 / int8 | 1.42× | 1.16× |
| Qwen3.5-0.8B | int8 | 1.46× | 1.04× |
| Qwen3.5-0.8B | fp4 / int8 | 1.46× | 1.18× |
| LFM2-2.6B | int8 | 1.50× | 1.01× |
| LFM2-2.6B | fp4 / int8 | 1.50× | 1.02× |
| Qwen3.5-2B | int8 | 1.48× | 1.01× |
| Qwen3.5-2B | fp4 / int8 | 1.46× | 1.02× |

- **prefill은 클럭에 거의 선형(1.42–1.50×)**: 한 런에서 여러 토큰이 가중치를 재사용해 대역폭이
  아니라 연산이 지배적이다. 150 MHz에서 LFM2.5-230M이 654–903 tok/s, 2.6B/2B도 58–138 tok/s.
- **decode는 큰 모델에서 1.01–1.02×**: DRAM이 상한이라 클럭이 늘지 않는다. LFM2-2.6B int8은
  39.0 ms/token(150 MHz)으로 100 MHz의 39.6 ms와 거의 같다.
- **작은 모델·fp4에서만 1.04–1.18×**: 고정 비용이 1/1.5이 되고, fp4의 4-bit 언팩/디퀀트는
  연산이라 클럭을 따라간다. 그래서 같은 모델에서 fp4가 int8보다 이득이 크다
  (Qwen3.5-0.8B: int8 +4 % vs fp4 +18 %).

## 원본 README.md(생산 카드)와의 비교

`README.md`의 결과 표는 Inspur YPCB-00338 (Kintex-7 `xc7k480t`, DDR3-1066 2채널, 4 GiB,
PCIe Gen2 x8)에서 133.33 MHz 생산 이미지로 잰 값이다. 같은 openTPU RTL·ISA·컴파일러·
시뮬레이터를 쓰지만, 카드가 바뀌면서 메모리 경로와 이미지 파라미터가 달라진다.

### 1. 카드와 메모리

| | README: YPCB-00338 | 이 U250 | 차이 |
|:--|:--|:--|:--|
| FPGA | Kintex-7 `xc7k480t`, 1 die, 28 nm | VU13P `xcu250-figd2104-2L-e`, 4 SLR, 16 nm | SLR 4개, LUT 약 4 × 400K |
| DRAM | 2 × DDR3-1066, 64-bit, 4 GiB | 4 × DDR4-2400, 72-bit ECC RDIMM, 64 GiB | **용량 16×, 페이로드 피크 4.5×** |
| DRAM 피크 | 17.07 GB/s | 76.8 GB/s (ECC 포함 버스 86.4) | 2채널 → 4 DIMM × 2 가상 채널 |
| 메모리 컨트롤러 | LiteDRAM (RTL) + 보정용 CPU 코어, `hostcal` | AMD MIG, DIMM당 512-bit AXI4 @ 300 MHz | RTL → 벤더 IP, 보정을 호스트가 안 함 |
| ECC | 없음 | 72-bit ECC + scrub, AXI4-Lite 카운터 (BAR0 `0x40000 + d×0x10000`) | U250만 |
| PCIe | Gen2 x8 (4 GB/s) | Gen3 x16 (15.75 GB/s) | 링크 4× |
| 코어 클럭 | 133.33 MHz (생산) | 100 MHz 개발 / **150 MHz** | 1.13× |
| 보드 관리 | — | BMC/LED/UART 없음 (`OTPU_WG_NOBMC`; SAFE에서 GOV_REG 0) | U250 보드 파일에 없음 |
| 플래시 | MCS `0x0` | MCS `0x01002000` (골든 이미지 뒤), bit 60–61 MB | 주소만 다름 |

### 2. 이미지/아키텍처 (같은 RTL, 다른 target)

| | README: YPCB-00338 | 이 U250 |
|:--|:--|:--|
| Slice | 1 (`S=1`) | 1 (`S=1`, 4 SLR 중 SLR2: 8 bridge half + `u_sys/u_board`) |
| 채널 | 2 물리, 64 B beat | 8 가상 (2/DIMM), 128 B beat, 채널당 8 GiB |
| 주소 | 채널당 2 GiB, 4 GiB | `AW` 36, `CAW` 26, 64 GiB |
| MXU | 4 columns, `MXU_E` 4, WG 1 (`PAIR`) | 8 columns, `MXU_E` 8, **WG 8** |
| 가중치 포트 W | 128 B/step × 133.33 MHz = **17.07 GB/s = DRAM 피크와 정확히 일치** | 1 KiB/step × 150 MHz = **153.6 GB/s = DRAM 76.8의 2×** |
| TMEM / IMEM | 64K / 32K words (m4) | 128K / 32K words |
| 이미지 포맷 | int8, fp4(4.25 bit) + int8 head | 같음 (측정도 두 포맷) |
| Variants | `m4`/`m8` | BCU1525 WG의 `:kt`, `:bhw`, `:bhw16`, `:ic`, `:wmx` (이 빌드는 기본값: 모두 off) |
| 비트스트림 | 모든 모델 하나 | 같음 (모델별 이미지는 DRAM에, 비트스트림은 하나) |

핵심 구조 차이는 **포트 W의 위치**다. 생산 카드는 128 B/step이 DDR3 2채널 피크와 정확히
같아서, decode가 DRAM에 묶이도록 설계되어 있다(README의 "decode is bound by DRAM", 실측
피크의 82–94 %). U250은 WG 8로 한 step에 1 KiB를 읽으므로 150 MHz에서 포트가 DRAM보다
2× 빠르다. 그래서 U250의 decode 상한은 배열이 아니라 DIMM이고, 클럭을 올려도 decode는
거의 늘지 않는다.

### 3. 같은 조건의 측정 비교 (device, tok/s)

README 표와 이 문서의 150 MHz 표에서 같은 모델·같은 포맷을 골랐다. 방법은 동일하다
(`tools/qual/perf.py`, 512-token 프롬프트, greedy 64 토큰, 호스트 argmax; README의 "device"는
카드 사이클만 센 값). 100 MHz 값은 위 표에 있다.

| 모델 | 가중치 | README decode | U250 decode | 배수 | README prefill | U250 prefill | 배수 |
|:--|:--|--:|--:|--:|--:|--:|--:|
| LFM2.5-230M | int8 | 59.0 | **244.1** | 4.14× | 295.6 | **654.3** | 2.21× |
| LFM2.5-230M | 4-bit, int8 head | 85.8 | **326.2** | 3.80× | 335.4 | **901.9** | 2.69× |
| Qwen3-0.6B | int8 | 21.6 | **85.8** | 3.97× | 92.1 | **206.8** | 2.25× |
| Qwen3-0.6B | 4-bit, int8 head | 31.3 | **114.2** | 3.65× | 103.4 | **261.1** | 2.53× |
| Qwen3.5-0.8B | int8 | 17.6 | **71.5** | 4.06× | 61.4 | **174.7** | 2.85× |
| Qwen3.5-0.8B | 4-bit, int8 head | 24.5 | **90.3** | 3.68× | 66.7 | **208.1** | 3.12× |
| LFM2-2.6B | int8 | 6.05 | **25.7** | 4.24× | 21.4 | **58.3** | 2.72× |
| LFM2-2.6B | 4-bit, int8 head | 10.96 | **43.1** | 3.93× | 20.6 | **106.0** | 5.15× |
| Qwen3.5-2B | int8 | 8.02 | **33.1** | 4.13× | 38.2 | **94.6** | 2.48× |
| Qwen3.5-2B | 4-bit, int8 head | 12.09 | **46.7** | 3.86× | 41.7 | **137.5** | 3.30× |

DRAM 사용률은 README가 카드 카운터로 82–94 %(17.1 GB/s 기준)를 보고했고, U250은 위 표의
유효 대역폭으로 59–87 %(76.8 GB/s 기준)다. 큰 모델끼리 비교하면 LFM2-2.6B int8이
생산 카드 94 % vs U250 87 %로 가장 비슷하다.

### 4. 차이가 의미하는 것

- **decode 3.65–4.24×**: 대역폭 차이 4.5×를 거의 다 받았다. 4.5×에 못 미치는 몫은 (a) 작은
  모델의 고정 비용, (b) DRAM 효율이다. 토큰당 가중치가 큰 모델일수록 4.2×에 가깝다.
- **prefill 2.2–5.2×**: MXU columns가 4 → 8로 2× 넓고 클럭도 1.13×라 기본 2.2×가 되며,
  fp4에서는 생산 카드의 prefill이 더 연산/대역폭에 묶여 3–5×까지 벌어진다. prefill은 가중치를
  여러 토큰이 한 런에서 재사용하므로(512 토큰을 64–137런) 대역폭보다 연산량이 지배적이어서,
  U250의 넓은 배열이 그대로 이득이 된다.
- **용량 16×**: README는 "Qwen3.5-4B의 int8 이미지가 4 GiB를 넘어" 올릴 수 없고, MoE는
  expert를 호스트에서 스트리밍한다. U250은 64 GiB라 Qwen3.5-4B는 물론 35B-A3B(약 35 GB)도
  통째로 올릴 수 있다(아직 측정 안 함).
- **링크 4×**: prefill 컴파일/이미지 전송과 큰 모델의 호스트 왕복이 줄어든다. 다만 decode는
  카드 안에서 끝나므로 링크가 decode 속도를 바꾸지는 않는다.
- **같은 것**: RTL, ISA, 시뮬레이터, 컴파일러, 호스트 스택, 모델 이미지 포맷, "모든 모델에
  비트스트림 하나"라는 구성은 그대로다. 카드별 차이는 target 파일(`targets/*.toml`)과
  보드 wrapper뿐이다.

## 생산 카드(DDR3-1066)와 비교 — LFM2-2.6B

`docs/lfm2.md`의 생산 이미지(133.33 MHz, DDR3-1066, 피크 17.1 GB/s)가 같은 모델을 잰 값과
나란히 두면, U250(DDR4-2400 ECC)의 이득이 그대로 decode로 나타난다.

| LFM2-2.6B | 생산 카드 (133 MHz, DDR3) | U250 (100 MHz) | **U250 (150 MHz)** | 배수 (150/생산) |
|:--|--:|--:|--:|--:|
| decode, int8 | 6.05 tok/s | 25.3 | **25.7** | 4.2× |
| decode, fp4 | 10.96 tok/s | 42.2 | **43.1** | 3.9× |
| prefill, int8 | 21.4 tok/s | 38.9 | **58.3** | 2.7× |
| prefill, fp4 | 20.6 tok/s | 70.7 | **106.0** | 5.1× |
| decode 중 DRAM | 16.1 GB/s (94 %) | 65.6 (86 %) | **66.6 (87 %)** | 4.1× |

생산 카드는 피크의 94 %까지 쓰지만 U250은 87 %다. U250의 남은 13 %는 DRAM 효율(리프레시,
채널 턴어라운드)과 토큰당 고정 비용이고, 클럭을 올려도 가중치 스트림 구간은 늘지 않는다.

## 병목 해부: decode는 DRAM, prefill은 MXU

같은 카드에서 두 단계의 병목이 다른 이유는 **가중치 재사용 횟수**다. MXU는 한 번 읽은
가중치 그룹을 M개 행(토큰)에 재사용한다(`docs/weight_groups.md` §4: 그룹은 DRAM에서 한 번
와서 FIFO에서 M번 replay된다). decode는 M=1, prefill은 M=4–8이다.

### 1. 세 단계 지붕

```text
DRAM 76.8 GB/s ──×2── port W 153.6 GB/s ──×2 FLOP/B── MXU 307 GFLOP/s
```

| | 100 MHz | 150 MHz | 근거 |
|:--|--:|--:|:--|
| DRAM payload | 76.8 GB/s | 76.8 GB/s | 4 DIMM × 8 B × 2.4 GT/s (72-bit ECC 버스의 64/72) |
| port W | 102.4 GB/s | 153.6 GB/s | 1 KiB/step (8 ch × 128 B) |
| MXU int8 | 204.8 GFLOP/s | 307.2 GFLOP/s | 8 columns × 128 MAC/cycle |
| MXU fp4 | 409.6 GFLOP/s | 614.4 GFLOP/s | packed PE: 2 rows/DSP |
| 기계 균형점 | 2.67 FLOP/B | 4.0 FLOP/B | MXU ÷ DRAM |

port W는 100 MHz에서 DRAM의 1.33×, 150 MHz에서 2×다. MXU는 port W의 2×다.
즉 **150 MHz 이미지의 port W와 MXU 여유는 decode의 batch 2를 위한 것**이고, batch 1
decode에서는 DRAM만 병목이다.

### 2. 로우플라인: M이 병목을 정한다

가중치 1바이트는 int8에서 1개, fp4에서 2개의 weight다. 한 weight는 M개 행에 대해
MAC 1회씩 하므로, 가중치 바이트당 연산은 int8 `2M FLOP/B`, fp4 `4M FLOP/B`다.

| | decode | prefill |
|:--|:--|:--|
| M (행/런) | 1 | 4–8 |
| 가중치 재사용 | 1× | 4–8× |
| 산술 강도 (int8) | 2 FLOP/B | 8–16 FLOP/B |
| 150 MHz 지붕 | DRAM 76.8 GB/s | MXU 307 GFLOP/s |
| 실측 | 59–87 % | 큰 모델 94–99 %, 작은 모델 60–75 % |

fp4는 연산 피크와 바이트당 weight 수가 동시에 2배라 균형점은 그대로 M=2다. 즉
**M=1은 메모리, M=2는 균형점, M>2는 연산**이 이 카드의 기본 분기다.

### 3. decode: DRAM 지붕

decode는 토큰마다 가중치 전체를 한 번 읽는다. 시간은

```text
t_token ≈ W / BW_eff + t_fixed
```

| 모델 | W/토큰 | 76.8 GB/s 바닥 | 실측 (150 MHz) | 실효 BW | MXU 사용률 |
|:--|--:|--:|--:|--:|--:|
| LFM2-2.6B int8 | 2.60 GB | 33.8 ms | 39.0 ms | 66.6 GB/s (87 %) | 44 % |
| Qwen3.5-2B int8 | 1.90 GB | 24.8 ms | 30.2 ms | 63.1 GB/s (82 %) | 41 % |
| LFM2.5-230M int8 | 233 MB | 3.0 ms | 4.1 ms | 56.9 GB/s (74 %) | 37 % |
| Qwen3-0.6B int8 | 604 MB | 7.9 ms | 11.7 ms | 51.8 GB/s (68 %) | 34 % |

- 큰 모델은 DRAM 바닥의 82–87 %까지 간다. 남은 13–18 %는 리프레시, 뱅크 충돌,
  read/write 턴어라운드, ECC, 레이어 경계의 고정 비용이다.
- 작은 모델은 59–74 %다. 가중치 스트림에 비해 attention/KV, RMSNorm, 양자화, 샘플링,
  레이어 경계, 로짓 경로 같은 고정 비용이 커서다. 150 MHz에서 LFM2 계열은 대략
  `t = W/67 GB/s + 0.7 ms`, Qwen 계열은 `t = W/71 GB/s + 3 ms`로 맞는다.
- 포트 W는 153.6 GB/s로 DRAM의 2배지만, decode는 DRAM이 공급하는 76.8 GB/s만큼만
  step을 진행할 수 있다. 그래서 **MXU는 34–44 %만 쓰고**(100 MHz에서는 46–64 %),
  클럭을 올려도 가중치가 오지 않아 빨라지지 않는다.
- 100→150 MHz에서 2B급 decode가 1.01–1.02×, 작은 모델이 1.04–1.18×인 이유다.

**batch 2가 균형점이다.** 150 MHz LFM2-2.6B int8 decode는 MXU 44 %, DRAM 87 %를 쓴다.
두 시퀀스를 한 가중치 패스로 처리하면(M=2) MXU는 88 %, DRAM은 87 %가 되어 **거의 2×**가
된다. 100 MHz에서는 MXU가 이미 64 %라 batch 2가 128 %가 되어 연산에 걸린다. 그래서
“150 MHz + batch 2”가 자연스럽고, batch 4는 136–176 %로 연산 포화라 4×가 안 난다.
README의 Qwen3-0.6B “4 clients 78 tok/s vs 1 client 25”가 3.1×인 것도 같은 이유다.

**fp4**는 decode에서 토큰당 바이트를 0.53–0.69×로 줄인다. 150 MHz의 이득은 1.26–1.68×다:
LFM2-2.6B 1.68×(0.553× 바이트), Qwen3.5-2B 1.41×, LFM2.5-230M 1.34×(head int8) / 1.56×
(head fp4), Qwen3-0.6B 1.33×, Qwen3.5-0.8B 1.26×. 100 MHz에서는 1.12–1.67×로 작은 모델의
이득이 더 작았는데, 바이트가 줄어든 만큼 속도가 늘지 않는 구간(4-bit 언팩/디퀀트와 고정
비용)이 있었기 때문이다. Qwen3.5는 tied embedding이라 head가 0.8B에서 257 MB(32 %),
2B에서 514 MB(27 %)다. **body만 fp4로 내리면 이 27–32 %가 int8로 남으므로**, head까지
내려야 표의 1.41–1.56×가 나온다.

### 4. prefill: MXU 지붕

prefill은 한 런의 M개 행이 가중치 그룹을 FIFO에서 replay하므로, 토큰당 가중치 바이트는
`W/M`이다. 150 MHz에서 prefill 중 DRAM은 20–50 %만 쓴다:

| 모델 | body MACs/토큰 | 150 MHz prefill | 달성 FLOP/s | 307 GFLOP/s 대비 | prefill 중 DRAM |
|:--|--:|--:|--:|--:|--:|
| LFM2-2.6B int8 | ~2.47 B | 58.3 tok/s | ~288 GFLOP/s | 94 % | 25–49 % |
| LFM2.5-230M int8 | ~163 M | 654 tok/s | ~213 GFLOP/s | 69 % | ~25 % |
| Qwen3-0.6B int8 | ~444 M | 207 tok/s | ~184 GFLOP/s | 60 % | ~20 % |

- 큰 모델은 MXU 피크의 94–99 %에 붙는다. prefill이 클럭에 거의 선형(1.42–1.50×)인 이유다.
- 작은 모델이 60–75 %인 것은 DRAM 때문이 아니라, 레이어 경계·attention·norm·activation·
  작은 M 때문에 배열에 bubble이 생기기 때문이다. 그래도 limiter가 clocked logic이라
  클럭을 따라간다.
- **LM head는 prefill의 마지막 런, 마지막 행에서만** 계산된다. 그래서 prefill의 토큰당
  MACs는 body 기준이고, 이미지 바이트를 토큰당으로 나누는 방식은 prefill에 맞지 않는다.
- fp4는 packed PE가 한 DSP에서 2행을 곱해 연산 피크를 2×로 만든다. LFM2-2.6B prefill은
  1.82×(fp4 피크의 85 %), Qwen3.5-2B는 1.45×(~60 %)다. 작은 모델은 non-MM 작업이 희석해
  1.19–1.38×다(Qwen3.5-0.8B 1.19×, Qwen3-0.6B 1.26×, LFM2.5-230M 1.38×).
- M=8 기준 LFM2-2.6B prefill은 DRAM을 25 %밖에 안 쓰므로 아직 **약 4×의 메모리 여유**가
  있다. 지금 prefill을 더 빠르게 하려면 DRAM이 아니라 클럭·fp4·M(TMEM)·non-MM 커널을
  봐야 한다.

### 5. 실전 요약

| | decode | prefill |
|:--|:--|:--|
| 가중치 재사용 | 1× (M=1) | 4–8× |
| 산술 강도 | 2 FLOP/B | 8–16 FLOP/B |
| 실제 지붕 | **DRAM 76.8 GB/s** | **MXU 307 GFLOP/s** |
| 달성률 | 59–87 % | 큰 모델 94–99 %, 작은 모델 60–75 % |
| 클럭 100→150 | 1.01–1.18× | 1.42–1.50× |
| 주요 레버 | fp4, batch 2/MTP, DRAM 효율 | 클럭, fp4, M/TMEM, non-MM 커널 |
| 100 vs 150 | 100이 M=1에 균형적 | 150이 prefill·batch 2에 유리 |

### 6. 오해 방지

- **`MXU_STARVE` 1–5 %, `DRAM_WAIT` 0–4 %가 낮다고 병목이 없는 게 아니다.** 둘은 스텝
  단위 stall 카운터이고, 깊은 FIFO/read-ahead가 latency를 숨긴다. 포화는 “스톨”이 아니라
  **실효 대역폭/클럭 스케일링**으로 나타난다.
- **`perf.py`의 DRAM 카운터는 이 이미지에서 port W 가중치 스트림을 세지 못한다.** 위
  실효 대역폭은 이미지의 가중치 바이트와 device 사이클로 계산한 값이다. `perf.py`가
  출력하는 “38.4 GB/s의 4 %”는 2채널 기준이라 U250에는 맞지 않는다.
- **86.4 GB/s는 72-bit 버스의 raw이고, 페이로드는 76.8 GB/s다.** 비율은 76.8 기준으로
  봐야 한다.
- **512 토큰에서는 KV/attention이 작지만**, 8k 이상에서는 KV 읽기/쓰기와 attention이
  커져 decode의 고정항과 prefill의 O(L²)가 병목을 이동시킬 수 있다.
- **wall 주의**: 100 MHz 측정은 150 MHz 빌드가 같은 호스트에서 병행 실행되어 prefill wall
  (컴파일 포함)이 노이즈가 있다(예: LFM2.5 int8 prefill wall 84.8 vs 150 MHz 223.5 tok/s).
  device 사이클과 decode의 device tok/s는 무관하다.

## 다음 연구 방향: 이 카드로 무엇을 할 수 있나

측정이 남긴 세 사실이 연구 질문을 정한다.

1. decode는 `t ≈ W/BW_eff + c`다(W = 토큰당 가중치 바이트). 5개 모델이 모두 이 선에 붙고,
   2B급은 DRAM 바닥의 82–87 %, 작은 모델은 59–74 %다.
2. prefill은 `t ≈ MACs/(MXU × f)`다. 큰 모델은 MXU 피크의 94–99 %, 클럭에 1.42–1.50× 선형.
3. U250은 **64 GiB / 76.8 GB/s**다. 용량은 2×BCU1525(4-slice)와 같고 대역폭은 절반이다.
   즉 이 카드는 **capacity-rich, bandwidth-poor**다.

그래서 질문은 “FLOP을 어떻게 늘리나”가 아니라 **“바이트당 토큰을 어떻게 늘리나”**다.

### 후보 목록 (예상 이득 × 난이도 순)

| # | 연구 | 근거 (측정) | 첫 실험 | 예상 | 난이도 |
|--:|:--|:--|:--|:--|:--|
| 1 | 카드 위 speculative decode (MTP / n-gram) | decode 1패스 = 1토큰, DRAM 82–87 % | `docs/mtp.md` phase 3: RunPos + IMEM 루프 | Qwen3.5-2B 33→~53, 0.8B 71→~96 tok/s | 중 |
| 2 | 64 GiB 상주 대형 모델 + 보드 간 스케일링 법칙 | 35B-A3B가 2×BCU1525에서 66.8 tok/s @ 130 GB/s | 35B-A3B 상주 이미지, slot 1 | 30–34 tok/s (DRAM 모델) | 중 |
| 3 | DRAM 효율 87 → 93 % | 실효 63–67 GB/s vs 76.8 | interleave/bank/FIFO/read-ahead 스윕, `perf.py` 카운터 수정 | 2B급 decode +5–8 % | 중 |
| 4 | 작은 모델 prefill bubble | MXU 60–75 % (2.6B는 94 %) | phase별 사이클 계정, pipelined run, `tmem_pump`, `wmx` | prefill +15–25 % | 중상 |
| 5 | 포맷 Pareto (head/embed 포함) | head가 25–32 % (2.6B 제외) | `tools/formats_scan.py` + U250 dKL frontier | decode +10–20 % | 하중 |
| 6 | 256k 컨텍스트 스케일링 | Qwen3.5 hybrid (4층 중 1층만 full attention) | position 512 → 128k 스윕 | 병목 이동 지도 | 중 |
| 7 | 클럭 150 → 170 MHz | `acc_clk` 153.1 MHz가 한계 | acc 파이프라인/2x retime | prefill +12 %, decode ~0 | 상 |
| 8 | 에너지·비용 | tok/s/W, $/tok | `xbutil` 전력 + 부하 스윕 | 경제성 비교 | 하 |

### 1. 카드 위 speculative decode — decode 벽을 직접 공격

decode는 토큰마다 가중치 전체를 한 번 읽는다. MTP는 **한 번의 가중치 패스로 1+a개 토큰**을
내는 유일한 소프트웨어 레버다(`docs/mtp.md`: verify run = 런타임 위치의 multi-row prefill run,
accept = 초안과 일치하는 최장 prefix). RTL 변경이 없고, phase 2까지 ISA 시뮬레이터에서
greedy 토큰이 plain decode와 같음이 확인됐다. 남은 것은 phase 3, 카드 위 루프다.

| 모델 | drafter | 150 MHz decode | 투영 | 근거 |
|:--|:--|--:|--:|:--|
| Qwen3.5-0.8B | MTP head (1.35×) | 71.5 | ~96 | phase 0 acceptance |
| Qwen3.5-2B | MTP head (1.59×) | 33.1 | ~53 | phase 0 acceptance |
| LFM2-2.6B | n-gram 3>2 (1.07×) | 25.7 | ~27.5 | n-gram, 추가 가중치 0 |
| Qwen3-0.6B | n-gram 3>2 (1.10×) | 85.8 | ~94 | n-gram |
| LFM2.5-230M | n-gram 3>2 (1.07×) | 380 | ~407 | n-gram |

- **n-gram부터** 하는 것이 싸다. drafter가 prompt lookup이라 추가 가중치·추가 패스가 없고,
  코드/요약처럼 반복이 많은 워크로드에서 바로 이득이 난다.
- MTP head는 verify run이 M행을 쓰므로 **batch 2와 같은 MXU 여유**를 쓴다. 150 MHz에서
  LFM2-2.6B의 MXU 44 %가 verify run에서 88 %가 되는 구조가 그대로 적용된다.
- 측정할 것: (a) U250 프롬프트에서의 실제 acceptance, (b) verify run의 c₂(행 수 × 비용),
  (c) wall이 아니라 device 토큰당 사이클. `docs/mtp.md` §7의 `(1+a)/(c₂+c_draft)`가 그대로
  예측식이다.

### 2. 64 GiB 상주 대형 모델 — “같은 모델, 다른 보드”로 roofline 검증

2×BCU1525는 64 GiB·32채널·153.6 GB/s로 35B-A3B를 66.8 tok/s에 돌린다(`docs/x2.md`).
U250은 같은 64 GiB를 8채널·76.8 GB/s로 갖는다. 모델이 DRAM-bound라면 **토큰당 바이트는
보드와 무관**하므로 U250의 예측치는 단순 비례다.

| 모델 (2×BCU1525, 150 MHz) | 토큰당 바이트 | 2카드 실측 | U250 투영 (87 % 가정) |
|:--|--:|--:|--:|
| Qwen3.6-35B-A3B | 1.96 GB | 66.8 tok/s | **~34 tok/s** |
| GPT-OSS-20B | 2.51 GB | 52.8 tok/s | ~26 tok/s |
| Qwen3.8-27B (fp4) | 14.6 GB | 9.30 tok/s | ~4.6 tok/s |

- 이 실험이 이 카드에서 가장 값어치 있는 **가설 검정**이다. 맞으면 “토큰당 바이트 ÷ 실효
  대역폭”이 보드·모델·포맷을 가로질러 예측한다는 뜻이고, 틀리면(예: 35B가 20 tok/s)
  단일 슬라이스의 stream engine/DSTEP이나 expert 배치가 병목이라는 뜻이다. 어느 쪽이든
  논문의 핵심 그림이 된다.
- 전제: 35B-A3B int8 ≈ 35 GB가 64 GiB에 들어가고, 호스트 RAM 125 GB에 체크포인트가
  올라간다(이 머신은 가능). 모델은 아직 `models/`에 없으므로 받아야 한다. MoE는
  `opentpu/host/streamed.py`의 expert pool을 “전부 카드에”로 두는 구성이 필요하고,
  GPT-OSS-20B는 hidden 2880이라 `alveo-u250:kt` variant로 빌드해야 한다.
- 8B/14B dense도 같이 넣으면 `tok/s = BW_eff/W` 선 위의 점이 5개 → 9개로 늘어난다.
  U250의 64 GiB는 **128k 컨텍스트 KV**도 가능하게 한다(Qwen3-0.6B KV ≈ 59 KB/token(int8),
  128k에서 ~7.6 GB).

### 3. DRAM 효율: 87 %의 나머지 13 %를 찾기

2B급 decode는 76.8 GB/s 중 63–67 GB/s만 쓴다. 남은 13–18 %는 리프레시, 뱅크 충돌,
read/write 턴어라운드, ECC, 레이어 경계다. 이걸 93 %로 올리면 **2B급이 5–8 %** 빨라진다
(큰 모델일수록 이득이 크고, 작은 모델은 고정 비용에 가려 더 작다).

- **측정 인프라 먼저**: `perf.py`의 DRAM 피크가 2채널(38.4 GB/s)로 계산돼 있고, 이 이미지에서
  port W 가중치 스트림을 세지 못한다. 4 DIMM/8채널/76.8 GB/s로 고치고 채널별 카운터를 넣어야
  스윕이 의미를 가진다.
- **스윕**: DIMM 내부 4 KiB interleave를 2/8 KiB로, 가중치의 채널·뱅크 배치(레이어 순서 vs
  채널 순서), KV 쓰기를 가중치 읽기와 다른 DIMM으로 분리해 턴어라운드 제거, `NAT_RD`/
  `NAT_XSTG`/`FIFO_DEPTH` read-ahead, 128 B vs 2 KiB AXI burst.
- **기대**: 87 → 92–93 %면 LFM2-2.6B decode 39.0 → 36.5 ms다. 2B급에서 +5–8 %는 fp4(+41 %)
  보다는 작지만 **정확도 비용이 0**이고, 작은 모델의 고정 비용과도 독립으로 곱해진다.

### 4. 작은 모델 prefill의 bubble — 60–75 %를 85 %로

큰 모델은 이미 MXU 94–99 %라 남은 게 없다. 작은 모델(0.23–0.8B)은 60–75 %이고, 이 손실은
DRAM이 아니라 **non-MM 구간**(레이어 경계 drain, RMSNorm/quantize, attention, 작은 M)이다.

- 먼저 **phase별 사이클 계정**을 만든다: 한 레이어를 gate/up/down MM, qkv/o MM, attention,
  norm/quant, 경계로 쪼개 각각의 사이클과 bubble을 표로. `docs/scoreboard.md`와 trace로 가능하다.
- 그다음 `docs/tiled_prefill.md`의 **restructured run**(attention을 MCOLS/G 행씩 묶어 K/V
  스트림, 다음 head의 projection을 이전 head의 attention과 겹침)을 U250에 이식한다.
  `tmem_pump`(TMEM 2× pumped, 이미 `TMEM_PMP=1`)와 `wmx variant`(MXU_PUMP, WPB 2)도 같이 본다.
- **기대**: 0.23B 654 → 750–800, 0.6B 207 → 240–260 tok/s. prefill은 클럭에 선형이므로
  이득이 그대로 남는다.

### 5. 포맷 Pareto — head/embedding이 작은 모델의 25–32 %

토큰당 바이트에서 head(tied embedding)가 차지하는 비중은 LFM2.5-230M 68/242 MB = **28 %**,
Qwen3.5-0.8B 257/796 MB = **32 %**, Qwen3.5-2B 514/1936 MB = **27 %**, Qwen3-0.6B
157/639 MB = **25 %**, LFM2-2.6B 136/2610 MB = **5 %**다(tied가 아닌 모델은 LM head가 따로
있다). 측정에서 head까지 fp4로 내린 LFM2.5가 head int8 대비 decode 1.34 → 1.56×가 된 것이
이 비중과 맞는다(100 MHz에서는 +26 → +44 %). 즉 작은 모델에서 “body만 fp4”는 25–32 %의
바이트를 int8로 남기는 선택이다.

- `docs/formats.md`의 규칙(dKL% ≤ 0.1 × decode 이득%)을 U250의 바이트 비중으로 다시 풀면,
  작은 모델은 **body보다 head/embedding을 먼저 내리는 것**이 최적일 수 있다.
- 산출물: 모델별 **tok/s vs dKL Pareto**와 knee. 균일 fp4 대비 추가 5–15 %(투영), 정확도
  손실은 int8 대비 측정 가능한 수준으로 유지.
- 이건 “4-bit를 쓸까”가 아니라 **“어느 바이트를 먼저 지불할까”**라는 질문이라, 카드의
  대역폭/용량 비대칭을 가장 직접적으로 이용한다.

### 6–8. 컨텍스트, 클럭, 에너지

- **컨텍스트**: Qwen3.5는 4층 중 1층만 full attention이다(나머지는 linear attention). 512 /
  2k / 8k / 32k / 128k에서 decode·prefill을 재면, full-attention 모델(Qwen3-0.6B)은 KV가
  O(L)로 자라며 기울기가 변하고 Qwen3.5는 거의 평평할 것이다. “긴 컨텍스트가 싼 모델”과
  “64 GiB라 128k가 되는 카드”가 만나는 지점이 이 카드만의 데모다.
- **클럭**: `core_clk` fmax는 187.3 MHz인데 `acc_clk`가 153.1 MHz에서 막는다. acc 파이프라인을
  한 단계 더 쪼개거나 2x 도메인을 재타이밍하면 165–170 MHz가 가능하고, prefill이 +10–13 %
  된다(decode는 그대로). 전력/열 마진도 같이 재야 한다.
- **에너지**: `xbutil`/센서로 부하 시 전력을 읽어 tok/s/W와 $/tok를 낸다. 사용 중고 U250은
  값이 싸고 64 GiB라, “memory-bound 소형 모델에서 FPGA가 GPU보다 전력·비용당 우위인가”를
  숫자로 답할 수 있다.

### 실행 순서 (제안)

| 단계 | 기간 | 내용 | 산출물 |
|:--|:--|:--|:--|
| 0 | 2–3일 | `perf.py` 카운터/피크 수정, 벤치 하네스 고정 | 재현 가능한 표 |
| 1 | 2–3주 | n-gram decode(카드), 256k 컨텍스트 스윕, 전력 측정 | decode +7–10 %, 컨텍스트 지도 |
| 2 | 4–8주 | MTP phase 3, 35B-A3B 상주, DRAM 스윕 | +50 % decode, 보드 간 법칙 |
| 3 | 8–12주 | prefill bubble, 포맷 Pareto, 170 MHz | prefill +20 %, Pareto |

### 논문으로 묶는다면

- **주장**: “이 카드에서 LLM 추론의 성능은 FLOP이 아니라 **토큰당 바이트**로 결정되고,
  그 바이트를 줄이는 네 레버(포맷, speculation, 배치/M, 캐시/용량)의 최적 조합은 보드의
  대역폭/용량 비율이 정한다.”
- **기여**: (1) U250 5모델 × 2클럭 roofline, (2) 같은 모델을 1카드/2카드에서 재는 **보드 간
  검증**, (3) 카드 위 speculative decode와 batch 균형점의 상호작용, (4) 정확도 예산 아래
  포맷 Pareto, (5) 64 GiB가 가능하게 하는 30B MoE·128k 컨텍스트 데모, (6) 비트스트림/하네스
  artifact.
- **평가 축**: tok/s, tok/s/W, $/tok, 정확도(dKL/perplexity), 그리고 “호스트 스트리밍 없이
  한 카드에서”라는 조건. README의 생산 카드(YPCB-00338, 2×DDR3-1066)와 2×BCU1525가 좋은
  비교군이다.
- **주의**: 위 표의 U250 투영은 모두 **DRAM 비례 가정**이다. 35B/27B처럼 슬라이스 수가
  다른 경우 stream engine·expert 배치가 먼저 막을 수 있으므로, 측정 전에는 “예측”으로만
  표기한다.

## 150 MHz 빌드

`build/vivado_alveo_u250_wg_150`, `CORE_MHZ=150` (2026-12-01 17:41 완료).

| | |
|---|---|
| WNS / WHS | **+0.028 ns / +0.009 ns** |
| `core_clk` | 6.664 ns, slack +1.325 ns (fmax 187.3 MHz) |
| `acc_clk` | 6.664 ns, slack **+0.134 ns** (fmax 153.1 MHz) — 가장 빠듯한 도메인 |
| `acc_clk2x` | 3.332 ns, slack +0.176 ns (fmax 316.9 MHz) |
| 이미지 | `otpu.bit` 60,405,723 B, `otpu.mcs` 166,130,120 B |

150 MHz에서 `acc_clk`가 153.1 MHz로 여유가 0.134 ns뿐이다. 160 MHz 이상은 이 도메인의
파이프라인/플로어플랜 작업이 필요하다. decode가 DRAM에 묶여 있으므로 다음 큰 레버는
클럭이 아니라 (1) fp4 기본화, (2) 배치/MTP, (3) prefill용 넓은 MXU(`wmx` variant)다.

측정이 끝난 뒤 bring-up을 내려 카드는 SAFE에 있고, 150 MHz 이미지는 JTAG로 올라간 채다
(플래시 불변). 다시 RUN으로 올리려면 `make bringup BRINGUP_ARGS="--hold 40"`; 전원을 껐다
켜면 플래시의 Xilinx shell로 돌아가므로 그때는 `make jtag BIT=build/vivado_alveo_u250_wg_150/otpu.bit`
로 다시 올린다.
