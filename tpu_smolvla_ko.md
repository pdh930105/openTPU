# openTPU 위의 SmolVLA 구성 (tpu_smolvla_ko)

SmolVLA는 lerobot의 vision-language-action 정책이다: SmolVLM2-500M VLM(SigLIP 타워 + 텍스트
스택)을 인코더로, 그 위에 더 좁은 Llama 스타일 익스퍼트가 토큰을 읽고, 플로우 매칭 액션
헤드가 미래 액션 청크를 Euler 스텝 10회로 디노이즈한다. openTPU에서는 MiniCPM-V가 밟은
순서 -- 참조 → 오라클 → 레지스트리 → 배치 계획 → DRAM 이미지 → 커널 -- 로 카드에 올리고
있다. 이 문서는 그 전체 구조의 요약이다 (자세한 것은 docs/smolvla.md, docs/smolvla_ko.md).

## 1. 모델과 체크포인트

- 정책: `bicmol/smolvla-libero` (HF hub 캐시), base VLM `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`
- 형상: hidden 960 / 익스퍼트 720 (0.75배), 텍스트·익스퍼트 각 16층 (hub의 32층 중 0..15만
  사용 -- 계획과 이미지는 이 절단을 적용), 중간폭 2560 / 2048, 헤드 15 쿼리 / 5 KV of 64,
  청크 50, Euler 스텝 10, 언어 48 토큰, state/action 차원 32, RoPE 파장 10000
- 어텐션 모드 `cross_attn`: 짝수층은 self(prefix 캐시 + 청크의 K/V), 홀수층은 cross
  (익스퍼트 자신의 `k/v_proj`로 재투영된 prefix 캐시)

## 2. numpy fp32 참조와 오라클 (완료)

- `opentpu/llm/smolvla.py`: torch 없이 numpy만 -- `Spec`/`VisionSpec`, `Reference`
  (embed_prefix → prefix 16층 프리필로 K/V 캐시 → denoise_step → euler 10스텝 sample_actions),
  `VisionReference` (SigLIP 타워 12층 + NaViT 위치 + pixel_shuffle connector)
- `tools/smolvla_hf.py`: lerobot의 torch 정책과 단계별 비교, tolerance 2e-4에서 **ALL PASS**
  (2카메라 e2e 액션 청크 rel 5.1e-5, 타워 3.2e-6, prefix 캐시 3.4e-6)
- 레지스트리: `load_spec`이 `type: smolvla` 분기, `MODELS`에 `smolvla-libero`/`smolvlm2-500m`
  hub id, `model_dir`이 `"hf:org/model"` 직접 지정

## 3. 배치 계획 (완료)

- `Placement.from_checkpoint`: 두 체크포인트를 헤더만 융합(가중치 없이)해 5 스테이지
  (타워 197 / connector 1 / 텍스트 147 / 익스퍼트 145 / 헤드 16 = **506 텐서**), K를 `S*D`
  청크로 패딩 (720→768, 960→1024, 320→384, 32→128, 1440→1536)
- 크기: native 864.6 MiB, 배치 bf16 895.8 / int8 447.9 / fp4 224.0 MiB -- YPCB-00338의
  4 GiB DRAM에 여유롭게 적재; 슬롯 초과 텐서 156개가 542조각으로 잘림
- `tools/smolvla_plan.py`: 임의 target 설계에 대한 리포트

## 4. 환경

- `uv sync --extra smolvla`가 `.venv`를 구성한다 (Python 3.12, lerobot 0.6.1, torch 2.11.0,
  transformers 5.5.4, numpy 2.2.6, pytest 9.2.0 -- 오라클의 ALL PASS가 나온 버전들,
  `uv.lock` 고정). `.venv/bin/python`으로 오라클/플랜/테스트 실행

## 5. DRAM 이미지 (완료)

- `Spec.image(cfg, W, ...)` → `Image`: Placement의 순서와 절단 그대로 506 텐서를 **바이트
  주소**에 배치 -- 행렬은 K 패딩 후 `Q.quantize_mxu`로 양자화 (int8/int4/fp4/nvfp4),
  norm/bias는 fp32 그대로
- 타워의 LayerNorm bias는 다음 linear의 bias로 fold (q/k/v는 LN1에서, fc1은 LN2에서;
  out_proj와 fc2는 원본 유지 -- 이들은 어텐션 출력과 gelu 출력에 작용)
- 영역들: 텍스트 스택 K/V 캐시 (16층 × 5 KV 헤드, VitKV 레이아웃, cap 토큰), 타워 작업
  영역 (P/E/X/Q/O, VitKV 스크래치), connector의 shuffled 행과 출력, prefix 행(960→1024
  패딩)/rope/마스크 타일, 익스퍼트의 suffix·크로스 마스크 타일과 suffix rope 행, 청크 행
  (720→768), time 임베딩, x_t/act(32→128), 그리고 접두부 K/V의 fp32 사본(`xk`/`xv`, 크로스
  8층)
- 실제 체크포인트: 가중치 453.9 MiB (스케일 포함), 전체 이미지 **495.5 MiB** / 4 GiB (cap 512,
  텍스트 스택 캐시 10.3 -- 익스퍼트의 크로스 8층이 재투영할 K/V의 fp32 사본 포함)
- `descriptors()`: 커널이 묶는 뷰 -- `q`/`t` (이름별), `text_layer(li)`, `expert_layer(e)`
  (크로스 레이어의 재투영 `cross_kv` 포함), I/O 영역
- `load_weights`: 융합 체크포인트를 참조 이름의 fp32 dict로 (정책의 사본이 hub를 이기도록
  -- `model.vlm_with_expert.vlm.` 접두사 전체 제거)

## 6. 카드 위의 커널 (진행 중)

### 완료: 타워와 connector
- `kernels/vit.py`의 phase 재사용 (SigLIP pre-norm 블록은 카드 ViT 커널이 이미 가정하는
  형태): `vit_embed` (패치 conv을 윈도우 행렬의 MM으로), `vit_qkv`, `vit_attend` (크롭 전체의
  양방향), `vit_out_mlp` (post_layernorm 포함)
- `vit_project` (새 phase): connector의 단일 MM -- K 12288이 TMEM을 초과해 `stationary`/
  `quantize_into`로 D-정렬 part 청킹
- `Vision` 드라이버: `programs()` (embed + 12×(qkv, attend, out) + project), `host_rows`
  (패치 행을 윈도우 순서로 K 패딩, NaViT 버킷화된 위치 id의 테이블 행), `encode` (백엔드에서
  구동, pixel_shuffle 재배열은 호스트)
- 검증: tiny 타워가 ISA 시뮬레이터에서 `VisionReference`와 행마다 **코사인 ≥ 0.999**
  (int8 가중치+활성), 실사이즈 12층 38개 프로그램 fit

### 완료: 호스트 측 prefix 구성
- `Prefix.compose`: 참조의 `embed_prefix` 입력을 그대로 받아 이미지 영역에 기록 -- 카메라 행
  (√hidden 스케일), 언어 행 (gather 후 스케일), state 행, pads/kinds/positions, 파장 10000의
  RoPE 행 (패딩 행은 마지막 실행 행의 위치를 반복), additive 마스크 타일
  (`kernels/attention.py`의 `Additive`: -0/-inf, MCOLS 행 쿼리 그룹 × ATTN_BLOCK 키 블록)
- `Reference.embed_prefix`와 `make_att_2d_masks`에 대해 **비트 단위 동일** (테스트 2개)

### 완료: 텍스트 스택 prefix 런
- `TextStack`: 층마다 두 프로그램 -- `prefix_kv`가 전 L행의 K(RoPE)와 V를 층의 캐시에
  append하고, 그 뒤 `prefix_layer`가 q, 전 캐시 위의 어텐션(prefix-LM additive 타일),
  o_proj, SwiGLU MLP를 한다. 양방향이라 층 안의 캐시가 먼저 다 차야 한다
- 둘 다 MCOLS 행의 마스크 그룹 위 하드웨어 루프(`row_groups`): 그룹 하나가 마스크 표 타일
  하나와 같고, V^T가 untiled(`VitKV`)라 루프 의존 토큰에 append된다. 잔차는 prefix 영역을
  그대로 쓴다 (투영의 K: 960→1024 패딩, 패드 열 0; RMSNorm 스케일은 실제 960 열)
- 검증: tiny 4층 스택의 전 층 캐시가 `Reference.prefix`와 행마다 **코사인 ≥ 0.999**
  (패딩 행 제외: 그 쿼리의 키가 전부 마스크되어 아무도 읽지 않는다), 실사이즈 16층 32개
  프로그램 fit (177행 접두부)

### 완료: 익스퍼트 디노이즈와 플로우 Euler 루프
- `Expert`: `suffix_embed`(action_in_proj + time 행 + action_time MLP, 바이어스 포함),
  16층(-- self 층은 청크 K/V를 VLM 층 캐시의 접두부 뒤에 append하고 둘 다 어텐션, 크로스
  층은 접두부만; q는 self가 P+r, 크로스가 0..chunk-1로 RoPE), `expert_head`(마지막 norm,
  action_out_proj, Euler 갱신 `x_t += dt·v_t`)
- 크로스 층의 K/V 재투영은 스텝 불변: 접두부 K/V 패스가 fp32 사본(`xk`/`xv`)도 쓰고,
  `prepare`가 접두부마다 한 번 `cross_prep`으로 캐시에 다시 쓴다 (int8 캐시는 MM 연산자가
  될 수 없다)
- 10 스텝은 같은 18개 프로그램(임베딩 + 16층 + 읽기); time 행은 호스트가 스텝마다 쓴다
- 검증: tiny에서 한 스텝 v_t와 8스텝 청크가 참조(`denoise_step`/`sample_actions`)와
  **코사인 ≥ 0.999**, 실사이즈 18개 프로그램 + 크로스 8층 fit

### 완료: 호스트 전처리와 정책 드라이버
- `resize_with_pad` (lerobot의 좌·상 패딩 bilinear, 오라클이 비트 단위 검증), `prepare_images`
  의 [-1,1] 스케일, `Policy.actions`: 관측 하나가 들어오면 카메라마다 타워+connector,
  compose, 텍스트 스택, 크로스 재투영(접두부 길이마다 한 번), 10 스텝의 Euler를 돌려 청크를
  낸다 -- 언어 토큰·패드와 state는 lerobot 프로세서 파이프라인(토크나이저, state 정규화)의
  것
- 검증: tiny 전체 파이프라인(타워→connector→prefix→텍스트 스택→익스퍼트→8스텝)이
  `Reference.sample_actions`와 행마다 **코사인 ≥ 0.999** (상대오차 1%), 전처리 규칙 테스트

### 완료: 엔진 통합
- `PolicyEngine`: 이미지·백엔드·드라이버 소유, lerobot의 액션 큐(`n_action_steps`만큼의
  청크 머리를 관측마다, 큐가 비면 청크 재실행 -- bicmol은 50=청크 전체), 크로스 재투영은
  접두부 길이마다 한 번, 런 카운터와 벽시계 수집
- 런은 백엔드 무관(`_run`: 시뮬레이터의 `run(args)`든 보드의 `start`+`wait`든) -- 보드
  방식으로도 같은 비트
- 검증: 큐 의미론(4관측에 청크 2회, 첫 두 관측은 같은 청크의 머리), start+wait 백엔드에서
  시뮬레이터와 비트 단위 동일

### 완료: 실체크포인트의 카드 쪽 골든
- `tools/smolvla_card.py`: 실체크포인트를 ISA 시뮬레이터 위에서 파이프라인 전체로 돌려
  스테이지마다 fp32 참조와 비교(카메라마다 타워, 되읽은 16층 캐시, 플로우의 청크),
  lerobot 오라클도 옆에 둔다 (~30분, 타워의 1024패치 작물이 대부분)

### 다음: 보드 세션
- 보드 백엔드 위의 정책 런(이미지의 DRAM 적재, 프로그램 영역)

## 7. 검증과 테스트

- 오라클: `HF_HUB_OFFLINE=1 .venv/bin/python tools/smolvla_hf.py` -- ALL PASS (52 checks)
- 테스트 43개 (녹색): 참조 14 + 계획 9 + 이미지 5 + 타워 4 + prefix 2 + 텍스트 2 + 익스퍼트 3
  + 정책 4 (`tests/test_smolvla{,_plan,_image,_tower,_prefix,_text,_expert,_policy}.py`) --
  체크포인트 없이 handmade tiny 모델로, 실체크포인트 검증은 오라클이 담당
- 규칙: 장치 측은 양자화된 W+A 골든과 대조 (기존 모델들의 `tools/validate.py` 체계),
  fp32 참조와의 거리는 양자화 비용

## 8. 커밋 흐름 (2026-10-31 -- 11-01)

| 커밋 | 내용 |
|---|---|
| f858734d | numpy 참조, 오라클 ALL PASS, 레지스트리, 배치 계획, 문서 |
| 153c166e | uv 환경 (`uv sync --extra smolvla`, uv.lock) |
| e29673ef | DRAM 이미지(Image), 융합 가중치(load_weights), 타워+connector 커널 |
| 78315fc9 | 호스트 측 prefix 구성(Prefix.compose), 마스크 타일 |
| 814c6dd8 | tpu_smolvla_ko.md: 전체 구조 요약 |
| 1acc603b | 커널 2-4단계: 텍스트 스택, 익스퍼트 디노이즈와 Euler 루프, 전처리와 Policy 드라이버 |
| 3c88a0bd | PolicyEngine: lerobot의 액션 큐, 보드의 start+wait 런 |

그 뒤 π0.5 (PaliGemma + Gemma 익스퍼트)와 GR00T N1.6 (Cosmos + AdaLN DiT)이 같은 순서로
온다 (참조 → 오라클 → 레지스트리 → 배치 → 이미지 → 커널).
