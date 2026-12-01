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

## 해석

- **decode**: 모든 모델이 토큰당 가중치 전체를 한 번 읽는다. 150 MHz 유효 대역폭은
  45–67 GB/s로 피크(76.8 GB/s)의 59–87 %이고, `MXU_STARVE` 1–5 %, `DRAM_WAIT` 0–4 %다.
  2B급은 82–87 %로 DRAM 벽에 붙어 있고, 0.23–0.8B급은 고정 비용 때문에 59–74 %다.
  남은 레버는 클럭이 아니라 **바이트 수(fp4)와 배치**다.
- **클럭**: prefill은 1.42–1.50×로 거의 선형이고, decode는 2B급 1.01–1.02×, 작은 모델
  1.04–1.18×다. decode가 DRAM에 묶여 있으므로 클럭 인상의 주된 이득은 prefill이다.
- **prefill**: 한 런에서 여러 토큰이 가중치를 재사용하므로 decode보다 2.3–2.9배 빠르다.
  150 MHz에서 0.23B가 654–903 tok/s, 2.6B/2B가 58–138 tok/s. 이 구간은 가중치 공급보다
  활성화/attention 연산이 지배적이라, 클럭과 배열 활용도(현재 LUT 22.8 %, DSP 12.3 %)가 레버다.
- **fp4**: LFM2-2.6B +67 %, Qwen3.5-2B +40 %, LFM2.5-230M +26 %(head int8) / +44 %
  (head fp4), Qwen3-0.6B +26 %, Qwen3.5-0.8B +12 %. head/embedding이 int8로 남는 비중이
  클수록 이득이 작다(Qwen3.5는 어휘 248k로 head가 토큰당 254 MB).
- **배치**: decode가 DRAM에 묶여 있으므로, 한 번의 가중치 패스로 여러 시퀀스를 처리하면
  같은 대역폭에서 토큰 수가 배수로 늘어난다. README의 Qwen3-0.6B "4 clients에서 78 tok/s"
  (1 client 25)가 그 예이고, `docs/mtp.md`의 MTP도 같은 원리다.
- **DRAM 카운터 주의**: `perf.py`가 보고하는 `DRAM read`(수 MB–수십 MB/token)는 이 이미지에서
  가중치 스트림을 세지 못한다(활성화/KV 트래픽만 보임). 위 "유효 대역폭"은 이미지의 가중치
  바이트와 device 사이클로 계산한 값이다. 또한 `perf.py`의 피크 계산(38.4 GB/s)은 2채널 ×
  8 B 기준이라 U250의 76.8 GB/s와 다르다.
- **wall 주의**: 100 MHz 측정은 150 MHz 빌드가 같은 호스트에서 병행 실행되어 prefill wall
  (컴파일 포함)이 노이즈가 있다(예: LFM2.5 int8 prefill wall 84.8 vs 150 MHz 223.5 tok/s).
  device 사이클과 decode의 device tok/s는 무관하다.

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
