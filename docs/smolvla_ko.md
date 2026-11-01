# openTPU의 SmolVLA

SmolVLA는 lerobot의 비전-언어-액션(VLA) 정책이다: SmolVLM2-500M VLM의 SigLIP 타워와 텍스트
스택이 인코더가 되고, 그 위에 더 좁은 Llama 스타일의 익스퍼트 트랜스포머가 토큰을 읽으며,
플로우 매칭 액션 헤드가 미래 액션 청크를 Euler 단계 `num_steps`번으로 디노이즈한다.
VLM 인코더는 관측 한 번(`embed_prefix`) 실행되고, 그 뒤로 익스퍼트가 반복되는 흐름에는
`sample_actions`가 있다. 이 단계의 카드 쪽 목표는 MiniCPM-V 통합이 시작한 것과 같다
(`docs/minicpmv.md`): 모든 조각이 lerobot 오라클과 검증되는 numpy fp32 참조, 그리고 커널
이전에 openTPU 설계 위에 모델을 종이 위에 올려보는 것 -- 레지스트리, 텐서 배치 계획,
검증.

## 1. 체크포인트

정책은 `bicmol/smolvla-libero`에 있다(HF hub 캐시, 자기 완결적 읽기: lerobot의
`SmolVLAPolicy`가 로드하며 config는 `type: smolvla`와 `vlm_model_name`으로 모든 것을
결정한다. VLM의 파인튜닝 사본은 정책의 자기 샤드 안에 함께 들어 있어, `model.vlm_with_expert.vlm.*`
키가 hub VLM 위를 덮는 방식이 양쪽에서 똑같이 작동한다). 베이스 VLM은
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`(`hub/models--HuggingFaceTB--SmolVLM2-500M-*`)
이고, `vision_config`의 원본과 connector의 전체 목록 -- 텐서 하나(이 모델에는 Perceiver
Resampler가 없다) -- 를 소유한다. 정책 config가 계산하는 나머지:

```
type=smolvla, vlm_model_name=HuggingFaceTB/SmolVLM2-500M-Video-Instruct
num_vlm_layers=16, num_expert_layers=16, expert_width_multiplier=0.75
chunk_size=50, num_steps=10, max_state_dim=max_action_dim=32, tokenizer_max_length=48
min_period=0.004, max_period=4.0, add_image_special_tokens=false
```

VLM 자체 형상(hidden 960, 15 heads / 5 kv x 64, intermediate 2560)은 텍스트 config가
주고, 익스퍼트의 폭은 multiplier(720), intermediate는 lerobot의 반올림(2048), 레이어는
16/16이라 `multiple_of`는 1이다(VLM 레이어마다 익스퍼트 레이어 하나).

## 2. numpy fp32 참조 (`opentpu/llm/smolvla.py`)

numpy만, torch 없이: 손으로 읽는 safetensors 헤더(`read_safetensors`, bf16은 `<< 16`
업캐스트)와 두 Spec(`Spec`: 텍스트+익스퍼트+플로우 형상; `VisionSpec`: 타워의), 그리고 두
런 사이드(`Reference`, `VisionReference`)가 `from_hf`로 융합 체크포인트에서 같은 규칙으로
로드된다: VLM 체크포인트 먼저, 정책의 `model.vlm_with_expert.*` 키가 그 위를 덮는다.
스테이지:

- **embed_prefix**: 이미지 토큰들, 언어 토큰 임베딩 x `sqrt(hidden)`(960), state는
  `state_proj`로 한 토큰 kind-1 -- 세 파트에 걸쳐 lerobot의 `make_att_2d_masks`: 접두부의
  kind 0, 접미부의 kind 1, 접두부의 K/V는 양방향처럼 공유.
- **RoPE · 어텐션 · 플로우**: `apply_rope`(lerobot의, 파장 10,000), additive BIG_NEG
  어텐션(eager 경로), time 임베딩의 `min/max_period` sin/cos 쌍, `euler`의
  `dt = -1/steps`.
- **denoise/sample**: 익스퍼트의 16 레이어가 매 2층마다 접두부가 채운 고정 K/V 캐시를
  크로스 어텐션한다(`self_attn_every_n=2`, mode `cross_attn`) 뒤, 래퍼의 action_time MLP와
  `action_out_proj`가 Euler 단계마다 나온다.
- **VisionReference**: 타워의 NaViT식 위치 아이디(`bucketize right=True` ==
  `np.searchsorted("right")`, clamp된 fractional 좌표), 패치 conv를 윈도우 `(c, kh, kw)`
  행 하나의 matmul로, 12개의 pre-norm 블록(LN → MFU heads, 바이어스) + `post_layernorm`,
  그리고 connector: `pixel_shuffle(scale_factor=4)`과 Linear(12288 → 960)(바이어스 없음;
  resampler 없음).

코드에 명시한 caveat: 타워의 `gelu_pytorch_tanh`와 `VisionSpec`의 모든 형상은
`image_size // patch_size` 버킷(32×32 = 1024 패치, 섞은 뒤 이미지당 64 토큰)이 주는 것이며
-- bicmol 정책은 이미지를 절대 마스킹하지 않아, 마스킹 경로는 transformers 타워를 합성
마스크로 검증했으나 정책은 쓰지 않는다.

## 3. 오라클 (`tools/smolvla_hf.py`)

환경은 프로젝트 자신의 것이다: `uv sync --extra smolvla` (pyproject.toml의 `smolvla` extra가
이 결과가 나온 버전들 -- lerobot 0.6.1, torch 2.11.0, transformers 5.5.4, numpy 2.2.6,
Python 3.12 -- 을 고정하고, `uv.lock`이 나머지를 잠근다). `HF_HUB_OFFLINE=1
.venv/bin/python tools/smolvla_hf.py`가 lerobot의 torch 정책을 numpy fp32 참조 옆에서 같은
입력으로 실행한다. 현재 결과:

```
time_embedding                 rel 0.0        embedding identical
embed_prefix.embs              rel 2.2e-9
prefix 캐시 K/V (16 레이어)     rel 최대 3.4e-6
denoise_step v_t (x2)          rel 2.5e-7 / 3.0e-7
sample_actions chunk           rel 7.2e-7
euler 일정 항등 테스트          rel 1.5e-7
resize_with_pad (4 형상)       rel 0 / 4.5e-8 (정사각형은 비트 단위)
prepare_images ([-1, 1])       rel 6.8e-8
vision tower (512x512)         rel 3.2e-6
vision tower (마스킹 8x12/32x32) rel 3.4e-6
vision tower (512x256)         rel 3.2e-6
vision connector + embed_image rel 1.5e-6
embed_prefix (2 cameras)       rel 1.3e-6
sample_actions (2 cameras)     rel 5.1e-5   ← 이미지 포함 전체 정책: ALL PASS
```

(허용오차 2e-4; 양쪽 fp32이므로 drift는 matmul 순서의 것.)

## 4. 레지스트리 (`opentpu/llm/__init__.py`)

`load_spec`이 config의 `model_type`, 또는 lerobot 정책의 `type`을 읽는다 --
`type: "smolvla"` → `smolvla.Spec.from_hf(policy_dir)`; VLM 체크포인트는 정책 config의
`vlm_model_name`으로 hub 캐시에서 자동 해석(`hf_snapshot`). `MODELS`는
`"smolvla-libero": "hf:bicmol/smolvla-libero"`와
`"smolvlm2-500m": "hf:HuggingFaceTB/SmolVLM2-500M-Video-Instruct"`를 얻었고, `model_dir`
은 `models/`의 짧은 이름 옆에 직접 `"hf:org/model"` 아이디도 받는다 -- VLA 체크포인트는
리포지터리가 아니라 HF hub 캐시에 산다.

## 5. 카드의 텐서 배치 계획 (`Spec.placement` / `Placement`)

`Spec.check(cfg, vision)`은 패딩으로 치유되지 않는 것만 잡는다: 익스퍼트의 쿼리 그룹
(15/5 = 3) vs MXU 컬럼(카드가 익스퍼트를 LM처럼 디코드하므로 LM들과 같은 게이트)과
스테이지마다 내부 K vs `ACT_BLOCKS * D`. 그 밖의 모든 것 -- SmolVLA의 720/960 폭 포함 --
은 `Placement`가 이미 흡수하는 청크 패딩이다:

```
target YPCB-00338 (S 1, D 128, MCOLS 4, ACT 128 blocks, DRAM 4 GiB) → check OK
```

`Placement.from_checkpoint(policy, vlm[, wformat, cfg])`은 두 체크포인트의 인벤토리를
(헤더만, 가중치 없이) 참조 네이밍의 스레드로 융합한다(`canonical`, `stage_of`) -- 다섯
스테이지, 이름은 `Reference` / `VisionReference`와 단어 하나까지 같다. 표 앞에 규칙 하나가
중요하다: **융합은 VLM의 텍스트 스택을 정책의 `num_vlm_layers`로 절단한다**. hub의
SmolVLM2는 텍스트 레이어 32개를 싣고 오지만 bicmol 정책은 16을 쓴다("정책의 사본은
0..15층, 참조가 읽는 것은 정책 오버레이의 그것"), 그래서 계획은 쓰이는 층만 남긴다 --
배치 총계는 모델 자신의 506 텐서이고, hub의 죽은 16층은 누구의 것도 아니다:

| 스테이지 | 텐서 | native MiB | 배치(bf16) | 패드 | 조각 @1,712,128B |
|---|---|---|---|---|---|
| tower (`vlm.model.vision_model.*`)    | 197 | 164.9 | 164.9 | 0  | 72  |
| connector (`vlm.model.connector.*`)   | 1   | 22.5  | 22.5  | 0  | 14  |
| text (`vlm.model.text_model.*`, `vlm.lm_head`) | 147 | 480.5 | 507.6 | 98 | 358 |
| expert (`vlm_with_expert.lm_expert.*`)| 145 | 190.5 | 197.3 | 96 | 96  |
| heads (`state/action/time/normalize*`)| 16  | 6.2   | 3.6   | 5  | 2   |
| **전체** (hub의 32 -> 쓰이는 16)       | 506 | 864.6 | 895.8 | 199 | 542 |

- 패드가 실제 이야기를 준다: 익스퍼트의 `720 -> 768` 행과 크로스 레이어의 `320 -> 384`,
  텍스트의 `960 -> 1024` (114 텐서), state/K의 `32 -> 128`, 그리고 패치 conv의
  `(768, 3, 16, 16)`을 윈도우 순서의 `(768, 768)` 매트릭스로(`from_hf_shape`).
- 모든 MM의 K는 모든 형식의 `S*D` 청크 안; uniform wformat이 쓰이는 모델 전체를
  배치한다: `bf16 895.8 MiB`, `int8 447.9`, `fp4/int4/nvfp4 224.0` -- 이 설계의 4-GiB
  DRAM 안에 모두 들며 (정책은 토큰 로짓을 내지 않아 `vlm.lm_head`도 가중치 이상을
  요구하지 않는다).
- 2단계 계획이 익스퍼트 슬롯으로 옮길 수 있는 것들(행 방향, `Placement.pieces`):
  1,712,128바이트 슬롯 위의 156 텐서가 542 조각으로 잘린다. resident-vs-staged의 최종
  결정은 커널이 존재할 때 MiniCPM-V의 `MAX_PIECE` 계열이 계속 판단한다.

`Spec.image`는 더 이상 스텁이 아니다: `Image`(opentpu/llm/smolvla.py, 커널 단계의 첫 걸음)가
융합 체크포인트의 텐서를 실행 형식의 바이트 주소에 놓는다 -- Placement의 순서와 절단 그대로,
모든 행렬은 K를 `S * D` 청크로 0 패딩해 quantize(int8/int4/fp4/nvfp4, `Q.quantize_mxu`)하고
norm과 bias는 fp32 그대로 -- 그 뒤 정책의 영역들: 텍스트 스택의 K/V 캐시(`cap` 토큰,
V^T는 untiled -- `VitKV`: prefix 커널이 마스크 그룹의 행들을 루프 의존 토큰에 append한다),
타워의 크롭 작업 영역과 KV 스크래치, connector의 행들, 접두부의 행들(투영의 K: hidden을
청크로 패딩한 960 -> 1024, 패드 열은 0), 그 RoPE 행과 additive 마스크 타일(호스트의),
익스퍼트의 suffix/크로스 마스크 타일과 suffix RoPE 행(호스트의), 청크의 행(익스퍼트의 K:
720 -> 768 패딩), time 임베딩, 플로우의 x와 액션(32 -> 128 패딩), 그리고 익스퍼트의 크로스
8층이 재투영할 접두부 K/V의 fp32 사본(`xk`/`xv`). 실제 체크포인트에서: 506 텐서(계획과 같음), 가중치 453.9 MiB
(스케일 포함, 계획 추정 447.9), cap 512에서 카드 4 GiB 중 495.5 MiB(텍스트 스택 캐시 10.3). `load_weights`가 융합
dict를 만든다(`Reference.from_hf`의 규칙, 정책 사본이 hub 위를 덮는다); 융합은
`model.vlm_with_expert.vlm.` 접두사 전체를 제거한다(정책 오버레이가 예전에는 `vlm.vlm.*`에
놓였고 -- 오라클이 통과한 건 이 체크포인트의 VLM 사본이 hub의 것과 같아서 -- 이제 오버레이가
이겨도 오라클은 여전히 통과한다). 커널의 뷰는 `descriptors()`: 이름별 `q`/`t`,
`text_layer(li)` / `expert_layer(e)`(크로스 레이어의 재투영은 `cross_kv`), I/O 영역은 Tensor.

## 6. 도구와 테스트

- 환경: `uv sync --extra smolvla`가 `.venv`를 만든다 -- Python 3.12에 lerobot 0.6.1,
  torch 2.11.0, transformers 5.5.4, numpy 2.2.6, pytest 9.2.0 (오라클의 ALL PASS가 나온
  버전들; pyproject.toml의 `smolvla` extra가 고정하고 `uv.lock`이 잠근다. lerobot 0.6.1은
  Python >= 3.12가 필요해 extra 전체에 마커가 붙었다). `.venv/bin/python`으로 오라클, 플랜,
  테스트를 실행한다.
- `tools/smolvla_plan.py` -- 임의 target 설계에 대한 배치 리포트(스테이지 표,
  uniform 형식별 fit, `--pads`로 패딩 폭 전부).
- `tools/smolvla_card.py` -- 실체크포인트 크기에서의 카드 쪽: ISA 시뮬레이터 위의
  파이프라인 전체(카메라마다 타워, 되읽은 접두부 캐시, 플로우의 청크)를 fp32 참조와,
  그 옆에서 lerobot 오라클과 비교(`--no-hf`로 생략). 약 30분, 타워의 1024패치 작물이
  대부분.
- `tests/test_smolvla_plan.py`(+test_smolvla.py의 14) -- 손으로 만든 정책/VLM 위의 9
  테스트: `load_spec`의 정책 분기, `model_dir`의 `hf:` 아이디, canonical 이름/스테이지
  규칙, 융합 인벤토리가 (절단 반영한) 보유 헤더 바이트와 같음, VLM 텍스트 스택의
  `num_vlm_layers` 절단, 청크 패딩과 슬롯 바이트 위의 행-단위 조각 절단, `Spec.check`
  통과/실패 메시지, bf16/int8/fp4 아래 DRAM fit, `from_hf_shape`의 conv 평면화.
- `tests/test_smolvla_image.py` -- 5개: Image의 배치(스테이지 순서, K 패딩, 절단),
  `build`의 round trip(행렬의 바이트가 패딩된 행의 quantizer), `descriptors`(텍스트/익스퍼트
  레이어, 크로스 레이어의 `cross_kv`), 형식과 한 슬라이스 규칙, `load_weights`가
  `Reference.from_hf`의 dict와 같음.
- `tests/test_smolvla_tower.py` -- 4개: ISA 시뮬레이터 위의 tiny 타워와 connector vs
  `VisionReference`(행마다 코사인 >= 0.999), `host_rows`의 패딩과 위치 id, 실사이즈
  12층의 38개 프로그램 fit.
- `tests/test_smolvla_text.py` -- 2개: ISA 시뮬레이터 위의 tiny 텍스트 스택 prefix 런,
  모든 층의 K/V 캐시를 되읽어 `Reference.prefix`의 것과 비교(행마다 코사인 >= 0.999;
  패딩 행은 제외 -- 그 쿼리의 키가 전부 마스크되어 아무도 읽지 않는다), 177행 접두부의
  실사이즈 스택 32개 프로그램 fit.
- `tests/test_smolvla_expert.py` -- 3개: ISA 시뮬레이터 위에서 한 디노이즈 스텝의 v_t
  (행마다 코사인 >= 0.999)와 8스텝 전체 청크(코사인 >= 0.999)를 `Reference.denoise_step`
  / `sample_actions`와 비교, 50행 청크의 실사이즈 익스퍼트 18개 프로그램과 크로스 8층
  fit.
- `tests/test_smolvla_policy.py` -- 4개: `Policy.actions` -- 한 관측(uint8 비정사각
  크롭과 정사각 fp32 카메라, 호스트의 resize_with_pad와 [-1,1])을 카드 파이프라인 전체
  (타워, connector, 접두부, 텍스트 스택, 익스퍼트, 8 Euler 스텝) 통과시켜
  `Reference.sample_actions`와 비교(행마다 코사인 >= 0.999), 전처리 규칙(좌·상 패딩,
  uint8 스케일), 그리고 `PolicyEngine`: lerobot의 액션 큐(관측마다 청크 머리의
  `n_action_steps`, 큐가 비면 청크 재실행, 크로스 재투영은 접두부마다 한 번 -- 런 수
  계산), 보드 방식(start+wait 백엔드: 프로그램 전체 start, 동작은 시뮬레이터의 것과
  비트 단위 동일).
- 위의 오라클 ALL PASS.

## 7. 여기서 남은 것

커널 단계, 큰 것부터. **완료: 타워와 connector** (`opentpu/llm/smolvla.py`의 `Vision`:
kernels/vit.py의 phase들 -- embed, qkv, attend, out_mlp(타워의 LN bias를 linear의 bias로
fold) -- 와 connector의 MM 하나인 `vit_project`(K 12288를 `stationary`/`quantize_into`
part로); `Vision.encode`가 백엔드에서 실행하고 pixel_shuffle 재배열과 NaViT 위치 행은
호스트; tests/test_smolvla_tower.py: tiny 타워의 행 vs `VisionReference` 코사인
fit). **완료: 호스트의 접두부 구성** (`Prefix.compose`: 카메라 행들 sqrt(hidden) 스케일,
언어 행 gather 후 스케일, state 행, pad/종류/위치, 파장 10000의 RoPE 행, additive 마스크
타일 -- kernels/attention.py의 `Additive`(-0/-inf), MCOLS 행의 쿼리 그룹 x ATTN_BLOCK의
키 블록; `Prefix`가 Image의 prefix/rope/mask 영역에 쓰고, tests/test_smolvla_prefix.py가
`Reference.embed_prefix`와 `make_att_2d_masks`에 대해 비트 단위로 확인). **완료: 텍스트
스택의 prefix 런** (`TextStack`: `prefix_kv`와 `prefix_layer`를 16층 각각 추적,
tests/test_smolvla_text.py). 모양은 접두부의 양방향 어텐션을 따른다 -- 인과적 rows-run일
수 없다: 한 층의 K/V 패스가 모든 행의 K(호스트의 RoPE 행에서)와 V를 층의 캐시에 먼저
append하고, 그 뒤에야 그 층의 런(q, 전 캐시 위의 어텐션 + prefix-LM additive 타일,
o_proj, SwiGLU MLP)이 잔차 행들을 읽고 다시 쓴다. 둘 다 MCOLS 행의 마스크 그룹 위 하드웨어
루프(`row_groups`)다: 그룹 하나가 마스크 표의 타일 하나와 정확히 같아(`Additive`, 키
블록마다), 그룹의 K/V가 루프 의존 토큰에 append되고(그래서 V^T가 untiled) 그룹의 행들은
prefix 영역 안의 자기 행들이다 -- 다른 작업 영역이 없고, 활성 폭이 투영의 K(960 -> 1024,
패드 열은 0; QACT는 D 블록 단위를 요구하고 RMSNorm의 스케일은 실제 960 열로 계산)에
머문다. 층마다 패스 하나에 프로그램 하나(접두부당 32개), 177행 bicmol 접두부가 카드에
추적된다. **완료: 익스퍼트의 디노이즈와 플로우의 Euler 루프** (`Expert`: `suffix_embed`,
`expert_self`/`expert_cross`, `cross_prep`, `expert_head`; tests/test_smolvla_expert.py).
청크의 행들은 층 사이에 자기 영역에 살고, 익스퍼트의 K로 패딩된다(720 -> 768; 액션
32 -> 128): `suffix_embed`는 `embed_suffix`(action_in_proj, 그 옆의 스텝 time 행,
action_time MLP -- 바이어스까지), 층은 체크포인트가 말하는 대로 번갈아 간다 -- self 층은
청크 자신의 K/V를 VLM 층 캐시의 접두부 행 뒤에 append하고 둘 다 어텐션하며(suffix 마스크:
접두부의 패드 + 청크의 인과 행), 크로스 층은 접두부 캐시만 어텐션한다(q는 참조의 재영점
위치 0..chunk-1로 RoPE) -- 그리고 읽기는 마지막 norm, action_out_proj, Euler 갱신
`x_t += dt * v_t`. 크로스 층의 K/V는 `linear(접두부 K/V, k/v_proj)`이고 스텝 불변이므로
`prepare`가 접두부마다 한 번 재투영한다. 접두부 K/V 패스가 그 행들을 fp32로도 써 두는데
(`xk`/`xv`), 카드의 캐시는 int8이라 MM 연산자가 될 수 없고 애초에 참조가 재투영하는 것도
fp32 행이다. 10번의 Euler 스텝은 같은 18개 프로그램(임베딩, 16층, 읽기)을 돌리고,
호스트가 스텝의 time 행을(카드에는 sin/cos이 없다), 카드가 x_t를 스텝 사이에 갱신한다;
tiny 청크는 참조와 코사인 >= 0.999. **완료: 호스트의 전처리와 정책 드라이버**
(`resize_with_pad` -- lerobot의 좌·상 패딩 bilinear, 오라클이 비트 단위 검증 --
`prepare_images`의 [-1,1] 스케일, 그리고 `Policy`: 관측 하나가 들어오면 카메라마다
타워와 connector, compose, 텍스트 스택, 크로스 재투영(접두부 길이마다 한 번), Euler
스텝들을 돌려 청크를 낸다; tests/test_smolvla_policy.py: tiny 전체 파이프라인이
`Reference.sample_actions`와 코사인 >= 0.999, 오라클의 전처리 체크들). 언어 토큰과 그
패드, state는 lerobot 프로세서 파이프라인(토크나이저, state 정규화)의 것 -- 모델의
수학이 읽는 것. **완료: 엔진 통합** (`PolicyEngine`: 이미지, 백엔드, 정책의 드라이버들,
lerobot의 액션 큐 -- 관측마다 청크 머리의 `n_action_steps`, 큐가 비면 청크 재실행, 크로스
재투영은 접두부 길이마다 한 번, 런의 카운터와 벽시계 수집; 런은 백엔드 무관 -- `_run`이
시뮬레이터의 `run(args)`든 보드의 `start`+`wait`든 돌려 같은 프로그램이 카드 방식으로,
비트 단위로). 실체크포인트의 카드 쪽은 `tools/smolvla_card.py`(배치 크기에서 ISA
시뮬레이터 위의 파이프라인 전체, 스테이지마다 fp32 참조와, 그 옆에서 lerobot 오라클과
비교; unit 테스트가 확인하는 것은 여전히 handmade tiny 모델 -- 다른 모델들의
`tools/validate.py` 체계처럼). 시뮬레이터 너머의 카드 세션에 필요한 것: 보드 백엔드의
이미지 적재와 프로그램 영역.

다음: 그 보드 런. π0.5와 GR00T N1.6은 같은 순서로 온다.
