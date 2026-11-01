# Graph Report - openTPU  (2026-11-01)

## Corpus Check
- 571 files · ~2,334,158 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 265 file(s) not represented in the graph (top: .patch 99, .tcl 50, .log 45)

## Summary
- 12319 nodes · 28903 edges · 567 communities (447 shown, 120 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 2376 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `3c88a0bd`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- qwen3.py
- pathlib
- SimTransport
- tiled.py
- Affine
- test_host.py
- test_qwen35_moe.py
- test_host_runs.py
- test_compiler.py
- _cfg
- test_offload_server.py
- test_vops.py
- model_dir
- test_qwen35.py
- MTPDecoder
- Spec
- _deltanet
- ExpertServer
- PoolFile
- runtime.py
- load_spec
- Sampling
- test_gemma4_moe.py
- Instr
- i2c.py
- Machine
- Engine
- ddrcal.py
- Board
- chat.py
- Layout
- board.py
- cal.c
- smi.py
- Chat
- prefill.py
- gen_ldc.py
- Path
- memcal.py
- test_selfcal.py
- diag.py
- remote.py
- fp32.py
- _open
- SimError
- load
- Run
- board_config
- XdmaTransport
- BoardDram
- Bus
- setup_pcie.sh
- _elem
- test_tourney.py
- .__init__
- test_ddrcal.py
- _chunk_srs
- Image
- accept.py
- current
- agents.py
- test_validate.py
- runstate.py
- BackendDram
- tempdir
- test_qual_sh.py
- Dram
- ndarray
- gen_core.py
- csr_pipe_check.py
- CompileError
- FakeCsr
- Image
- synth.py
- test_tiled.py
- Spec
- ChatApp
- dfii_q_check.py
- Weights
- qual.sh
- Steps
- .kept_row
- test_lens.py
- progcache.py
- _fake_w
- test_se_comp.py
- Cal
- run
- cachesim.py
- Golden
- bench_native.py
- fastmux.py
- op_checks
- main
- Spec
- build
- test_qual_refs.py
- test_isa.py
- otpu_delay
- FirmwareBuilder
- host/__init__.py
- test_se_vpu.py
- chat_tui.py
- openTPU
- main
- test_batch_steps.py
- test_autodecode.py
- refs.py
- RunVar
- bpi_image.py
- smolvla.py
- quantize_mxu
- full
- main
- Turn
- memtest.py
- .n
- LazyWeights
- _lfm2
- test_i2c.py
- test_offload.py
- test_waitw_rtl.py
- otpu_ld4
- test_fp.py
- otpu_vpu
- test_waits.py
- fw.py
- test_rules_reject
- power.py
- Profiler
- .build
- test_target.py
- card
- _attention_rows
- mx_formats.py
- Profile
- otpu_mem_ch
- test_chatmoe.py
- test_setup_pcie.py
- Lens floorplan: TPU execution and data-movement diagram
- .__init__
- WriteClocks
- relink.sh
- record
- isa_data
- streamed.py
- test_waitw.py
- emulate
- AXITraffic
- Reply
- VisionReference
- Target
- Spec
- test_mx.py
- test_writes_during_a_run_move_run_h2c_per_call
- Image
- main
- project
- Sim
- mtp_decode.py
- tourney/report.py
- test_smolvla_policy.py
- otpu_dma
- Weights
- test_smolvla_text.py
- _Child
- reference_logits
- cmd_em
- otpu_slice
- target.py
- seq/otpu_seq.sv
- test_lfm2_moe.py
- _FileCard
- Config
- _unit_run
- Server
- FP4 two-level weight format
- IsaCard
- Tiled prefill: more rows per weight pass, and the same machinery for MoE and many users
- router_trace.py
- f
- loadcal.py
- Detok
- _entry
- _repo
- memch_test.py
- run_sim
- pieces.py
- scoreboard.py
- to_data
- serve_bench.py
- otpu_mxu
- otpu_top
- test_skip_summary.py
- Results
- .__new__
- FakeEngine
- hf_reference.sh
- _model
- Gated DeltaNet
- Request
- build
- dataflow.py
- Spec
- ContextIO
- otpu_se_comp.sv
- otpu_vtree.sv
- Trace
- dn_chunk.py
- VisionImage
- reference.sh
- ypcb-00338/run_vivado.sh
- openTPU SMI chat screenshot
- BatchWorker
- test_scoreboard.py
- test_smolvla_tower.py
- route
- test_serve_api.py
- _peak
- Worker
- session16.sh
- session17.sh
- Progress chart image
- Scoreboard concurrency
- Architecture tournament
- Stream engine
- sampler
- WordCsr
- tb_se_comp
- otpu_ldc_mem.sv
- otpu_native_mem.sv
- LedgerSlice
- test_acquire_takes_hosts_in_order
- test_gates_go_through_execute
- card_session.sh
- Platform
- env.sh
- g2check.sh
- session12.sh
- session13.sh
- session14.sh
- session15.sh
- Roman Empire
- forever.sh
- HW
- vpu_hack.py
- key
- MCOLS=4 placement congestion
- tb_ldc_replay2
- tb_axil_iso
- tb_memch.sv
- chatmoe.py
- regtimer_check.py
- cache
- test_acquire_rereads_hosts_file_while_waiting
- Timing: the wire, and what flip-flops buy
- check_core.sh
- .__init__
- prompt_ids
- flash_jtag.sh
- program.sh
- otpu-selftest
- selfcal.py
- Expert
- _Drop
- BendMachine
- otpu_ldn_model
- tb_fp
- tb_se_vpu.sv
- test_smolvla.py
- PrefixCache
- test_preadv_resumes_short_reads
- test_preadv_iov_fills_as_preadv_and_resumes_short_reads
- test_stream.py
- card_moe.sh
- layer_major.sh
- session10.sh
- session18.sh
- session9.sh
- Eastern Roman Empire
- proxy_mxu_x2.sv
- sta.sh
- _Done
- Running-sum GATHER addressing
- Scoreboard range and slot reduction
- otpu_litedram_stub.sv
- DSP48E1
- BlobStore
- Quantization evaluation
- _fit_imem
- MCOLS=4 MXU state area
- test_quant.py
- otpu_dram.sv
- otpu_chmem.sv
- Dataflow: where the bytes go, and folding the VPU into the MXU
- TMEM study: fewer copies, pumped copies, more words
- vision
- Snapshots
- make_handler
- gen2.sh
- session5.sh
- session6.sh
- session7.sh
- session8.sh
- omarchy_test.sh
- path.sh
- gates.py
- Registered write strobes
- Floating point multiply rounding
- Floating point pipeline area reduction
- MXU DSP packing and post-adder
- Register critical MXU operands
- Quantization amax reduction tree
- VPU fold tree buffering
- Reuse lane FMADD for RSUM RSSQ
- Pride and Prejudice, Chapter 1 text
- Kintex-7 IOB Pin Mapping
- VPU
- test_serve_store.py
- opentpu
- Collective unit
- Full RTL design
- Implementation settings
- Cross-unit paths
- FIFO RAM reuse
- LUT-RAM command storage
- validate
- flow.py
- Macro
- cosim_cmd
- WX
- _Phases
- layer_cycles
- The BCU1525 (Virtex UltraScale+ VU9P, 4 x DDR4, PCIe Gen3 x16)
- IsaBackend
- vision_reference
- Image
- checkpoint
- emulate
- macro_pin_side.py
- MiniCPM-V 4.7 (35B-A3B) on openTPU
- The sequencer and the VPU: where the area goes, and what can give it back
- TMEM without copies
- warm_report
- RowTiles
- main
- wait_counts
- _tiny
- test_pure
- mtp_transplant.py
- srv.c
- lens.py
- prepare
- The workload scoreboard
- tmem_trace.py
- ndarray
- quantize_mx
- tile_model.py
- stream_program
- BendSlice
- _State
- test_a_streamed_chat_rolls_back_to_the_reply
- _image
- run.sh
- vpu_pump_lane.sv
- Sampler
- Cand
- The simulators in Bend
- reference.py
- The card's infrastructure: what it provisions, what the work uses, and what cutting it buys
- StreamDesc
- Vision
- test_serve_takes_image_url_parts
- _variant
- 3. Formats and accuracy
- otpu_quant
- RunWords
- ndarray
- footprint
- Checker
- conflict
- test_a_tiles_moe_prologue_takes_its_rows_at_once
- test_loadcal.py
- otpu-serve: an OpenAI-style server on the card
- The VPU: where it binds, and whether pumping or widening it pays
- bend_shadow.py
- tb_mx
- Batch
- test_model
- main
- gen_pins.py
- DSP48E2
- 4. Design sketch (task 3)
- MX MXU: accumulate in the column, scales as shifts, one epilogue per output
- test_lesim.py
- _tdesc
- gen_warm.py
- crops
- fake_w
- abl/otpu_seq.sv
- seq_vpu/report.py
- main
- dequant_async
- _g4_run
- mcpv2.sh
- mtps.sh
- The ASIC timing loop: RTL and physical design together
- 4.3 Image rows into the prompt
- a8x
- _main
- kv_report
- _kv_parts
- em_slotsim.py
- hostr21.sh
- mcpv3.sh
- openTPU on NanGate45 (OpenROAD)
- FakeBoard
- .build
- Tensor
- quantize
- parametrize
- .make
- test_restore_is_the_context
- _DeviceCodes
- emprol.sh
- command
- GateFailure
- nangate45-small with planned macro placement (OpenLayout)
- bcu1525/run_vivado.sh
- otpu_fpga_top_bcu
- 3.7 The production finals
- 6. Measurements
- card_fit.py
- BusBusy
- alloc
- column_parts
- _Detok
- .ids
- orfs_home
- SelfCal
- emc1.sh
- pooldisk.sh
- OpenROAD Init Script
- host_load_run
- 15. Chunked DeltaNet (proposal, parked, 2026-10-14)
- .size
- .can_generate
- gather_row
- seq_vpu/run_cosim.sh
- vpu_pump/run_cosim.sh
- _orfs
- kv
- StubEngine
- test_chat_loads_the_tokenizer_on_a_thread
- main
- WXT
- run_ms
- emdef3.sh
- emdef4.sh
- les1.sh
- mtp1.sh
- mtp2.sh
- pfB.sh
- acquire
- Macro Placement Checker
- Post-Route Timing Check (OpenROAD)
- Skill: Whole-die-with-pins image snapshot
- Skill: Macro pin-side highlight
- openTPU — 나이별 설명 (ELI5 / ELI10 / ELI20 / ELI40)
- em_pass_order
- build_jobs
- _nv
- fake_act
- MXAct
- base_top.sv
- tmem_nocopy/run_cosim.sh
- _hf_tiny
- traced
- emdef2.sh
- emdefault.sh
- mtpt.sh
- Q: Alveo U50에서 custom HW와 LLM 가속 연구를 할 때 openTPU와 Terafly 중 어느 기반이 적합한가?
- _Layers
- _Parts
- .serve
- serve
- mx_top.sv
- test_moe_fold.py
- Acc
- timed
- scoreboard_campaign.sh
- SKILL_planner.md
- Q: 현재 모델 구조의 TPU 구조는 어떻게 디자인되어있어?
- Q: TPU의 구조 중 MXU는 systolic array야?
- Q: 현재 해당 코드는 xilinx에 제공하는 api를 많이 쓴 형태야? 즉 다시 말해서 해당 systemverilog 구조를 들고가서 설계하면 설계하기가 어려운 구조야?
- Q: xilinx의 IP로 되어있다면 해당 IP를 걷어내고 verilog로 최적화를 한다거나 synopsis design complier로 디자인한다던가 하는 방법이 가능해? 내가 전체적으로 원하는 것은 가속기 unit 만 custom HW로 만드는 구조를 원해
- Q: xilinx 사의 DSP48E1 이 어떤 역할을 해주는 구조야?
- Q: 현재 MXU 구조를 이해할 수 있도록 그림을 그려줄 수 있어?
- Q: 그러면 현재 128x128 systolic array 라는거야?
- Q: systolic array를 위와 같이 만든 이유가 무엇이라고 설명하고 있어?
- prebuild
- server
- li
- mx_mxu/run_ooc.sh
- seq_vpu/run_ooc.sh
- tb_tmem_pump.sv
- vpu_pump/run_ooc.sh
- generic/otpu_tech_dsp.sv
- generic/otpu_tech_ram.sv
- gmoe
- mcpv1.sh
- greedy
- _fit_rows
- _lsq
- vivado_cmd
- host_mem
- tmem_nocopy/run_ooc.sh
- tmem_pump/run_ooc.sh
- tmem_pump/run_tb.sh
- tb_vpu_pump.sv
- tb_tech_ram
- Keep
- test_canvas_positions_match_hf
- test_families_define_the_same_rams
- chatmoe.sh
- 5.optimizer/SKILL.md
- get_die_core_info/SKILL.md
- get_macro_current_location/SKILL.md
- skills_openroad_flow/image_snapshot/SKILL.md
- small/README.md
- otpu_ld4_stub.sv
- .on_card
- .alert
- run_xsim.sh
- tmem_pump_top.sv
- vpu_pump/run_tb.sh
- otpu_trace.sv
- otpu_coll.sv
- .finish
- board_equiv.sh
- board_rtl
- Shared fp32 operators

## God Nodes (most connected - your core abstractions)
1. `Engine` - 399 edges
2. `board_config()` - 252 edges
3. `Config` - 230 edges
4. `CompileError` - 159 edges
5. `Board` - 159 edges
6. `Machine` - 158 edges
7. `load_spec()` - 147 edges
8. `Affine` - 127 edges
9. `FakeTransport` - 123 edges
10. `BoardBackend` - 118 edges

## Surprising Connections (you probably didn't know these)
- `3.2 The tiled run` --references--> `sub()`  [INFERRED]
  docs/tiled_prefill.md → opentpu/fp32.py
- `3.3 What stays in Python, and why` --references--> `SimTransport`  [INFERRED]
  docs/bend.md → opentpu/host/board.py
- `10.3 The slice-to-slice path at S > 1: the cross-NUMA link` --references--> `all_reduce()`  [INFERRED]
  docs/infra_hunt.md → opentpu/language.py
- `2. The model` --references--> `_attention()`  [INFERRED]
  docs/scoreboard.md → opentpu/llm/gemma4.py
- `5.2 Vision` --references--> `vision_reference()`  [INFERRED]
  docs/minicpmv.md → opentpu/llm/minicpmv.py

## Import Cycles
- 1-file cycle: `rtl/asic/otpu_asic_top.sv -> rtl/asic/otpu_asic_top.sv`
- 1-file cycle: `rtl/dma/otpu_dma.sv -> rtl/dma/otpu_dma.sv`
- 1-file cycle: `rtl/exp/mx_mxu/base_top.sv -> rtl/exp/mx_mxu/base_top.sv`
- 1-file cycle: `rtl/exp/mx_mxu/mx_top.sv -> rtl/exp/mx_mxu/mx_top.sv`
- 1-file cycle: `rtl/exp/mx_mxu/otpu_mx_lane.sv -> rtl/exp/mx_mxu/otpu_mx_lane.sv`
- 1-file cycle: `rtl/exp/mx_mxu/tb_mx.sv -> rtl/exp/mx_mxu/tb_mx.sv`
- 1-file cycle: `rtl/exp/seq_vpu/abl/otpu_seq.sv -> rtl/exp/seq_vpu/abl/otpu_seq.sv`
- 1-file cycle: `rtl/exp/vpu_pump/tb_vpu_pump.sv -> rtl/exp/vpu_pump/tb_vpu_pump.sv`
- 1-file cycle: `rtl/exp/vpu_pump/vpu_pump_lane.sv -> rtl/exp/vpu_pump/vpu_pump_lane.sv`
- 1-file cycle: `rtl/mxu/otpu_mxu.sv -> rtl/mxu/otpu_mxu.sv`
- 1-file cycle: `rtl/seq/otpu_seq.sv -> rtl/seq/otpu_seq.sv`
- 1-file cycle: `rtl/shell/otpu_board.sv -> rtl/shell/otpu_board.sv`
- 1-file cycle: `rtl/shell/otpu_trace.sv -> rtl/shell/otpu_trace.sv`
- 1-file cycle: `rtl/tech/asic/otpu_tech_ram.sv -> rtl/tech/asic/otpu_tech_ram.sv`
- 1-file cycle: `rtl/top/otpu_coll.sv -> rtl/top/otpu_coll.sv`
- 1-file cycle: `rtl/top/otpu_slice.sv -> rtl/top/otpu_slice.sv`
- 1-file cycle: `rtl/top/otpu_top.sv -> rtl/top/otpu_top.sv`
- 1-file cycle: `rtl/vpu/otpu_fpipe.sv -> rtl/vpu/otpu_fpipe.sv`
- 1-file cycle: `rtl/vpu/otpu_quant.sv -> rtl/vpu/otpu_quant.sv`
- 1-file cycle: `rtl/vpu/otpu_se_comp.sv -> rtl/vpu/otpu_se_comp.sv`

## Hyperedges (group relationships)
- **Shared openTPU Model Execution Stack** — docs_lfm2, docs_gemma4, docs_llama, docs_isa [EXTRACTED 1.00]
- **Shown accelerator data path from DRAM through compute and tiled memory to vector processing** — docs_img_lens_floorplan_dram_channels, docs_img_lens_floorplan_axi_ports, docs_img_lens_floorplan_mxu, docs_img_lens_floorplan_tmem, docs_img_lens_floorplan_vpu [EXTRACTED 1.00]
- **Board Performance and Memory Path** — docs_board, docs_litedram, docs_benchmarks [INFERRED 0.75]

## Communities (567 total, 120 thin omitted)

### Community 0 - "qwen3.py"
Cohesion: 0.02
Nodes (211): collections_abc, dataclasses, 4.8 KV: the layout and the format (the lead item), hashlib, itertools, math, numpy, The ISA simulator in Bend (bend/sim.bend, bend/machine.bend; docs/bend.md), as… (+203 more)

### Community 1 - "pathlib"
Cohesion: 0.02
Nodes (171): argparse, Macro placement candidates for the nangate45-small ASIC block (27 macros),…, main(), Path, Offline checks of the BCU1525 flow (no Vivado needed): - every Tcl script…, port bit -> package pin, widths(), xdc_ports() (+163 more)

### Community 2 - "SimTransport"
Cohesion: 0.03
Nodes (148): The Verilator model of the board (sim/verilator/tb_board.sv): the memory lives…, The model's collective unit runs GATHER (CAPS2 bit0): every multi-slice build,…, SimTransport, address_lines(), bandwidth(), channel_patterns(), demo_image(), demo_program() (+140 more)

### Community 3 - "tiled.py"
Cohesion: 0.02
Nodes (164): copy, 4.6 ISA and compiler, 4.2 Vision tower on the card, 14.3 Next, DevVar, _Probe, A value the program computes itself, in register `reg` (a Builder.scratch set…, res() (+156 more)

### Community 4 - "Affine"
Cohesion: 0.02
Nodes (120): Affine, KVDesc, QTensor, fp32 tensor in the slice's DRAM. Addresses in bytes, strides in elements., A weight matrix [rows, cols] in an MXU format -- the MXU's streamed operand:…, The descriptor of an [n, k] matrix in MXU format `fmt` ("int8", "int4", "fp4",…, Rows [r0, r0+nr), columns [c0, c0+nc) of which the first `valid` are real (the…, Tokens per V^T tile for a cache of `cap` tokens (cap itself: one tile, untiled). (+112 more)

### Community 5 - "test_host.py"
Cohesion: 0.02
Nodes (193): BoardBackend, ConfigMismatch, Run the loaded program until it halts; returns the counters. trace={"keep":…, The bitstream on the card and the host's configuration disagree., `base` (default board_config()) with the DRAM cut to what the model needs…, Engine backend on the card: images are written once, each token's program is…, Called by the Engine once it exists. A model image with 4-bit weights needs a…, The programs' words: one array (one slice), or slice s's at index s. (+185 more)

### Community 6 - "test_qwen35_moe.py"
Cohesion: 0.04
Nodes (67): em_pass_rows(), em_slots(), C, the entries of one expert an expert-major pass takes: em_pass_order's first.…, The slots a scratch of nbytes covers: the slot area's first ones, from the…, _cos(), _engine(), _hf_routed(), hook() (+59 more)

### Community 7 - "test_host_runs.py"
Cohesion: 0.05
Nodes (37): _otpu_lock(), fixture, parametrize, Who drives the card, and how a run ends (opentpu/host/board.py, runstate.py): a…, A Board closed, or a process ending (SystemExit, an uncaught KeyboardInterrupt)…, CTRL takes neither RUN nor LOAD while a channel is not calibrated (STATUS…, STATUS ECC_DED (sticky, fix-board's RTL) set during a run: a word it read was…, SIGTERM to a process that holds the card: SystemExit (exit status 143) instead… (+29 more)

### Community 8 - "test_compiler.py"
Cohesion: 0.08
Nodes (47): The MMs of `prog` whose drain cannot keep up with their array: [(pc, comment)].…, slow_drains(), compile_kernel(), Input, launch(), Output, `fmt`: an MXU format, "int8", "int4", "fp4" or "nvfp4" (a per-row fp32 scale…, Weight (+39 more)

### Community 9 - "_cfg"
Cohesion: 0.04
Nodes (47): assert_fill_is_transparent(), Step programs compiled with fill (qwen3.fill_logits, the card's streamed…, Gemma 4's sliding rings: 530 tokens (the ring of 512 wrapped), a snapshot at…, test_gemma4_rollback_inside_and_beyond_the_slack(), make(), _cfg(), _cos(), parametrize (+39 more)

### Community 10 - "test_offload_server.py"
Cohesion: 0.05
Nodes (98): An ISA simulator slice's DRAM (a uint8 array) as ExpertServer's memory., SimDram, _ahead_setup(), _answer(), _consistent(), _em_pitch(), _em_setup(), _empty() (+90 more)

### Community 11 - "test_vops.py"
Cohesion: 0.06
Nodes (51): deltanet_args(), _direct_program(), _dstep_as_vops(), _dstep_case(), _dstep_rtl_program(), f(), parametrize, The linear-recurrence VOPs (docs/isa.md): RDOT, OUTER and LOG2. ISA simulator… (+43 more)

### Community 12 - "model_dir"
Cohesion: 0.06
Nodes (66): arg_words(), The words ARG0..7 of a program's Builder.run_args for these values: argument k,…, model_dir(), Path, A short name from MODELS (models/<dir> of the repository, or an "hf:" hub id's…, ddr3_peak(), ddr3_plusargs(), dram_efficiency() (+58 more)

### Community 13 - "test_qwen35.py"
Cohesion: 0.05
Nodes (65): Each run's unit planned again (plan over its keys): a repeated part of the unit…, subs(), _chat_ids(), _cos(), _layers_dram(), _pair_parts(), fixture, parametrize (+57 more)

### Community 14 - "MTPDecoder"
Cohesion: 0.03
Nodes (145): mtp_engine(), MTPDecoder, pick(), MTPStats, A run; `tokens`: its rows' tokens, whose embedding rows the host writes first…, Feed `tokens` from Engine.pos in plain prefill's runs (qwen3.fit_chunk,…, The prompt goes layer by layer (a streamed MoE's Engine with layer_major and…, A snapshot keeps the residual row before it (by_layers: Engine.prefill_layers'… (+137 more)

### Community 15 - "Spec"
Cohesion: 0.03
Nodes (93): _qwen(), A small random Qwen3 (2 layers, hidden 256, 4 q / 2 kv heads of 128, vocab…, _tiny_qwen(), emulated_logits(), qk_gains(), qk_sigma(), sigma [head_dim]: the factors K's channels are divided by and q's multiplied by…, Layer p's q_norm and k_norm gains (fp32) as the device applies them: times and… (+85 more)

### Community 16 - "_deltanet"
Cohesion: 0.07
Nodes (66): 10.4 Proposal: PUT / PUTADD link engines, bw(), l2norm_rows(), x[h] * scale / sqrt(|x[h]|^2 + eps) for every row h of x [H, d]., silu(), all_reduce(), Sum `x` over all slices, replicated in all slices (an all-gather, then S-1…, _deltanet() (+58 more)

### Community 17 - "ExpertServer"
Cohesion: 0.05
Nodes (41): ExpertServer, _f32(), Expert g's entry in the host's copy: {slot, 1.0}, or {0, 0.0} for slot 0., The changed entries to the card: each changed 64-byte beat of the directory,…, A hint: the k global ids the layer's router picks on its input (docs/offload.md…, A need line (docs/offload.md 13.11): ids of one MoE layer that its expert run…, Expert-major: the runs are layer j's; no victim from layers j - 1, j and j + 1…, The next queued need gets a slot and is on its way (pending); False with none.… (+33 more)

### Community 18 - "PoolFile"
Cohesion: 0.05
Nodes (36): _libc_preadv(), _page_buf(), _parity(), PoolFile, preadv_iov(), ndarray, The split pool format of an n-byte expert (n a multiple of 128): the file's…, libc's preadv through ctypes (the GIL released for the call), or None. (+28 more)

### Community 19 - "runtime.py"
Cohesion: 0.05
Nodes (72): 1. Today's numerics (the reference), Compiled, ndarray, A V^T [d, cap] in its DRAM order (tiles of vt_tile(cap) tokens, see KVDesc),…, Inverse of vt_tiled: DRAM bytes -> V^T [d, cap]., vt_tiled(), vt_untiled(), design_config() (+64 more)

### Community 20 - "load_spec"
Cohesion: 0.02
Nodes (202): _build_one(), load_spec(), The Spec of a Hugging Face checkpoint directory, chosen by its config's model…, emulated_logits(), float64 decode with openTPU's quantization points and none of its rounding (as…, device_config(), has_lookup(), load_weights() (+194 more)

### Community 21 - "Sampling"
Cohesion: 0.09
Nodes (17): compile_bucket(), fits(), prog_slot(), ptab_words(), ndarray, What a chain slot holds for `prog` (one slice's): its assembled words, and when…, The chain table of `mode` for {blocks: assembled words}: [address,…, The sampled decode loop's parameters, as chat.sampler takes them: temperature… (+9 more)

### Community 22 - "test_gemma4_moe.py"
Cohesion: 0.06
Nodes (52): _cfg(), _cos(), _engine(), _moe_engine(), parametrize, _quant_eval(), Gemma 4 26B-A4B's parts of opentpu/llm/gemma4.py against Hugging Face…, The 320-wide MLP in blocks of 384 (int8 down) or 512 (4-bit) rows / columns,… (+44 more)

### Community 23 - "Instr"
Cohesion: 0.08
Nodes (38): What more than 64K words takes besides the RAM, addi(), argmax(), bar(), _check(), disassemble(), dstep(), f2i() (+30 more)

### Community 24 - "i2c.py"
Cohesion: 0.10
Nodes (33): _ArbitrationLost, cache_path(), _dev_line(), discover(), identify(), ina_identify(), _int(), linear11() (+25 more)

### Community 25 - "Machine"
Cohesion: 0.04
Nodes (100): Machine, args: the run's arguments (up to 8 words): R8..R15 start with them (0 without)., amask_table(), attention.Additive's mask tiles for a prompt run's rows (docs/prefill.md 9),…, gathers(), The simulated collective unit runs GATHER: at S > 1 always, at S = 1 unless the…, test_rtl's held collective on the BCU1525's board (S = 2: the collective…, test_collective_reads_held_behind_dma_reads_on_board_model() (+92 more)

### Community 26 - "Engine"
Cohesion: 0.03
Nodes (70): Bytes of these experts in the page cache (mincore over the file's pages), or…, Engine, layer_programs(), The worker process: the resident decode program of a bucket, assembled (one…, Engine.prefill_layers' run of `key`: (layer (-1: the embed run), blocks, rows,…, The worker process: layer_programs' program, assembled (one slice), and its…, Decoding on an openTPU backend: Qwen3, or any model whose Spec builds an image…, fn(*args), or the precompiled result (programs, or the worker process's… (+62 more)

### Community 27 - "ddrcal.py"
Cohesion: 0.08
Nodes (46): 6. XDMA: what the host leaves unused, 9. Report, bist(), bist_read_scan(), bist_start(), bist_wait(), CalError, calibrate_channel() (+38 more)

### Community 28 - "Board"
Cohesion: 0.03
Nodes (76): 11. DDR4 bring-up (`opentpu/host/ddr4.py`, `otpu-ddr4`), 5. The collective unit at S = 1, 6. WAITC in production (EXPERIMENTAL, off by default), D3. Config ROM: register map 4, Board, CardRunning, check_no_gather(), _lock() (+68 more)

### Community 29 - "chat.py"
Cohesion: 0.03
Nodes (105): gc, importlib, inspect, bend_backend(), Engine(..., backend=bend_backend()): a BendBackend per Engine., dram_layout(), The device DRAM in bytes: the image (weights, norms, I/O area and KV capacity,…, has_chat_template() (+97 more)

### Community 30 - "Layout"
Cohesion: 0.04
Nodes (32): (the started run's start, perf_counter; its time with no waits: the shortest of…, dram_of(), Layout, run(), ExpertServer's memory on `backend`: BoardDram on a card whose transport DMAs…, The thread reading these experts once into the page cache (warm_t). Its record…, Where path (a)'s words and slots live in the card's DRAM (byte addresses)., The words from `base` up (64-byte aligned), then the slots, layer after layer,… (+24 more)

### Community 31 - "board.py"
Cohesion: 0.05
Nodes (46): 3.1 The ISA simulator, 3.3 What stays in Python, and why, 3. What runs in Bend, 10.2 What moves more than once, _addr(), beat_at(), _dma_lock(), _DmaLock (+38 more)

### Community 32 - "cal.c"
Cohesion: 0.10
Nodes (49): hw_rd_fn, hw_wr_fn, m72, selfcal_cfg, stdint, bist(), cal_channel(), calibrate() (+41 more)

### Community 33 - "smi.py"
Cohesion: 0.07
Nodes (47): csv, devname(), _bar(), bus_id(), caps_rows(), caps_text(), _csv_num(), csv_row() (+39 more)

### Community 34 - "Chat"
Cohesion: 0.06
Nodes (27): int, Chat, take(), started(), shown(), on_run(), _common(), _Picked (+19 more)

### Community 35 - "prefill.py"
Cohesion: 0.03
Nodes (93): A prompt run reads rows the host writes before it (host_rows: ple_host's…, check_args(), How each run-time variable moves from one token to the next: tok is the sampled…, Every run-time variable has an update rule and stays an exact fp32 integer in…, The state block for generating up to n tokens after token `tok` at position p., rules(), state_words(), chunks() (+85 more)

### Community 36 - "gen_ldc.py"
Cohesion: 0.08
Nodes (28): litedram_core_crossbar, litedram_frontend_ecc, litex_soc_cores_ecc, litex_soc_interconnect_stream, migen_fhdl_verilog, The production controller's LiteDRAM ControllerSettings that differ from the…, check(), gen() (+20 more)

### Community 37 - "Path"
Cohesion: 0.16
Nodes (16): execute(), lint(), local_prune(), models_dir(), perf(), Path, subprocess.run for tools/omarchy_test.sh, with the timeout counted from the…, Runs one gate command in a test slot; returns the CompletedProcess (stdout +… (+8 more)

### Community 38 - "memcal.py"
Cohesion: 0.08
Nodes (40): Chan, Channel ch's view of the CSRs: channel 0 keeps the one-channel image's names…, wanted() for the card behind Board b: a LiteDRAM bitstream with ECC (the board…, wanted_on(), core_cpu(), csr(), describe(), ecc() (+32 more)

### Community 39 - "test_selfcal.py"
Cohesion: 0.09
Nodes (37): compare(), fws(), ldtest3e(), make(), phy(), fixture, parametrize, The calibration CPU's firmware (tools/litedram/selfcal_fw) against the host… (+29 more)

### Community 40 - "diag.py"
Cohesion: 0.05
Nodes (52): config_summary(), One line describing the bitstream `info` (Board.info()) reports (otpu-selftest,…, dev(), cycle_check(), _describe(), Diag, diagnose(), driver_state() (+44 more)

### Community 41 - "remote.py"
Cohesion: 0.14
Nodes (33): busy(), count_cmd(), fetch(), full(), full_cmd(), idle(), jobs(), native() (+25 more)

### Community 42 - "fp32.py"
Cohesion: 0.11
Nodes (49): add(), bits(), _canon(), chain_max(), chain_sum(), exp2(), _exp_add(), f32() (+41 more)

### Community 43 - "_open"
Cohesion: 0.12
Nodes (19): _finish(), fmt(), _g4_shapes(), _g4_spans(), main(), _open(), ppl(), DRAM bytes a token reads of the weights (rows and scale rows) under fmt(kind,… (+11 more)

### Community 44 - "SimError"
Cohesion: 0.10
Nodes (22): 8. Implementation plan, _overlap(), ndarray, RuntimeError, Execute one instruction (or mark the slice as waiting on a collective)., Whether WAITW ins's condition holds on its DRAM word now (no effect: poll takes…, WAITW's DRAM read: if its condition holds, T[R[rb] + w2] = the word's bits and…, DSTEP: every input (q, k, v, e, beta and each state row) is read before the… (+14 more)

### Community 45 - "load"
Cohesion: 0.03
Nodes (161): jit(), `x` is an unnamed temporary, so the op may overwrite it in place. `rc` is its…, unnamed(), block(), attention_layer(), Full decode attention block for one token at position `pos`: xn =…, operand(), The gathers' one-hot operand (oh) from its DRAM descriptor (the image's… (+153 more)

### Community 46 - "Run"
Cohesion: 0.09
Nodes (19): git(), load_component(), main(), Path, Merge the base branch into the champion when it has moved (other components'…, The champion's metrics, measured once per champion commit (cached)., The cache file of a commit's full build. Keyed by what the build reads, not the…, The full board build of commit `sha` at the target clock: cached in runs/_full/… (+11 more)

### Community 47 - "board_config"
Cohesion: 0.03
Nodes (83): board_config(), The configuration of the target the environment selects…, ndarray, A chain slot's contents for `prog` (generate.slot_words): its words, and with…, RtlBackend, copy_programs: chunks of CHUNK words in two TMEM buffers, programs of whole LD…, test_copy_programs_fit_imem_and_copy(), skipif (+75 more)

### Community 48 - "XdmaTransport"
Cohesion: 0.04
Nodes (42): device_config(), The Config of the bitstream that `info` (Board.info()) describes: MCOLS and…, The card through the Xilinx XDMA driver (dma_ip_drivers/XDMA/linux-kernel).…, Close the device files and release the lock (the transport is unusable after)., Wait until (reg & mask) == val. Back-to-back reads (~1 us each over PCIe) for…, All reads in one simulation, in order (a later flush starts a fresh machine)., XdmaTransport, regs() (+34 more)

### Community 49 - "BoardDram"
Cohesion: 0.06
Nodes (29): BoardDram, The card's DRAM as ExpertServer's memory at the link's rate (a BoardBackend's…, depth pairs of page-aligned buffers for an expert's two channel runs (a shorter…, A staging pair the worker is done with (waiting for it: wait_s)., Per staging pair, an nbytes record's RUN / 2-byte pieces of the two runs, in…, Per staging pair, an nbytes record's iovec template [block, run, (address,…, The block ranges an expert of nb blocks is read and DMAed in: one, or with…, The channel that holds the beat at `at` (64-byte aligned). (+21 more)

### Community 50 - "Bus"
Cohesion: 0.13
Nodes (14): Bus, fn(), fn(), (SCL, SDA) as the pins read., Release SCL (SDA as given) and wait out a slave's clock stretching., Both lines high for `idle` seconds. SCL low throughout the busy timeout:…, Up to 9 SCL pulses with SDA released until SDA reads high (a slave finishes the…, One byte out, MSB first; True if the slave acknowledged. (+6 more)

### Community 51 - "setup_pcie.sh"
Cohesion: 0.16
Nodes (34): bad(), bind_cards(), busy(), cards(), check_card(), conf_poll(), die(), do_check() (+26 more)

### Community 52 - "_elem"
Cohesion: 0.15
Nodes (15): _blocks(), e2m1_code(), _elem(), quant_block(), _quant_rows(), quant_two(), E2M1 magnitude code of |x| (0..7): round to nearest, ties to the even code,…, Quantize scaled elements to the element grid; returns the dequantized element… (+7 more)

### Community 53 - "test_tourney.py"
Cohesion: 0.05
Nodes (17): m(), Tests for the architecture tournament harness (tools/tourney): the accept rule,…, Every RTL file of the card's build (the target ypcb-00338's file list) is some…, The queue for an omarchy test slot is no part of a gate's timeout: the clock…, omarchy had no free test slot for 2 h (the script's exit 2): the gate queues…, A diff whose last hunk ends in an empty context line survives being saved…, test_accept_area_needs_target_fmax(), test_accept_area_rule() (+9 more)

### Community 55 - ".__init__"
Cohesion: 0.07
Nodes (31): OTPULiteDRAM, SoCCore, phy "wl": WL7DDRPHY with each channel's WriteClocks MMCM (docs/litedram.md…, AXIStub, BIST, CRG, DQSPhase, I2CPins (+23 more)

### Community 56 - "test_ddrcal.py"
Cohesion: 0.07
Nodes (13): FakeCard, FusedCard, opentpu.host.ddrcal (LiteDRAM DDR3 calibration from the host) against its…, BAR0 of a host-calibrated bitstream: REGMAP 3, CAPS bit27 (unless `hostcal` is…, A LiteDRAM card for otpu-selftest: FakeTransport's registers, with CAPS bit27…, otpu-selftest on `card`, stopped after its calib stage (the scrub fails)., otpu-selftest opens its Board without check (its link stage reads the ID…, A phase that does not follow its shifts, or stays busy: the move ends with a… (+5 more)

### Community 57 - "_chunk_srs"
Cohesion: 0.14
Nodes (21): _chunk_srs(), dequant_blocks(), dequant_gathered(), dequant_records(), dequant_row(), _onehot_q(), pack_records(), ndarray (+13 more)

### Community 58 - "Image"
Cohesion: 0.08
Nodes (19): Image, bound(), kv(), layer(), SimpleNamespace, The writes of a run's rows from the tables the host keeps, before the run: with…, Global expert g (layer g // E, expert g % E) in its slot's bytes, the norm gain…, The host's expert server on the backend's DRAM (moe.serve). (+11 more)

### Community 59 - "accept.py"
Cohesion: 0.08
Nodes (32): accept(), accept_fmax(), accept_unit(), area_delta(), area_eq(), combine(), cycle_delta(), fitness() (+24 more)

### Community 60 - "current"
Cohesion: 0.03
Nodes (104): builtins, current(), s = q.K^T for tokens [t0, t0+n) of head state `st` (_Head) into `out`; the MXU…, _scores(), post(), The card's side of a mailbox the host serves (opentpu/host/offload.py: seq, a…, WAITW until the host has served every request posted to the mailbox at mbox…, A request: after the fence (the host's row is free), the ids (fp32, a [k] tile)… (+96 more)

### Community 61 - "agents.py"
Cohesion: 0.10
Nodes (30): AgentError, build_cmd(), effort_for(), expand(), hypothesis_prompt(), hypothesis_prompt_fmax(), hypothesis_prompt_unit(), implement_prompt() (+22 more)

### Community 62 - "test_validate.py"
Cohesion: 0.08
Nodes (33): _checkpoint(), _gemma4(), _norms(), fixture, parametrize, qwen3_int8(), tools/validate.py: the CPU golden (Hugging Face with openTPU's quantization)…, Per prompt, teacher forced on the device's tokens against the quantized golden:… (+25 more)

### Community 63 - "runstate.py"
Cohesion: 0.03
Nodes (76): atexit, fcntl, _cmdline(), DeviceBusy, DeviceLock, _exit_on_signal(), _foreground(), _held_by() (+68 more)

### Community 64 - "BackendDram"
Cohesion: 0.06
Nodes (17): BackendDram, PollPacer, A mailbox of its own for rows the host keeps (Gemma 4 E4B's PLE records,…, Serves the card's row requests: request seq names one id (the card posts it…, At image load: an empty mailbox., ExpertServer.rebase's: between runs, seq and served back to 0 from SEQ_REBASE…, Serve the card's request if it posted one since the last served; returns 1 if…, BoardBackend.host for its servers (an ExpertServer, a RowServer) that sleeps… (+9 more)

### Community 65 - "tempdir"
Cohesion: 0.10
Nodes (22): _alive(), fstype(), install(), _on_signal(), Path, The SIGTERM / SIGHUP handler, where theirs is the default; from the main thread…, Remove parent's simulator directories (otpu_*) whose marker names a process of…, A new simulator directory (a Path) under root(), removed when the block ends;… (+14 more)

### Community 66 - "test_qual_sh.py"
Cohesion: 0.11
Nodes (32): _git(), skipif, test_ships_its_own_tree_and_drops_what_it_no_longer_tracks(), run(), fixture, parametrize, qual(), env() (+24 more)

### Community 67 - "Dram"
Cohesion: 0.13
Nodes (11): Dram, Write / read back LFSR data on row 0; the wrong bits per lane (rising and…, test(), per DQ bit: its wrong reads (both edges of every phase)., Bit i of lane m alone (ddrphy_dly_sel_bits masks the lane's bitslip strobes)., PHY reset, the JEDEC sequence, every delay and bitslip reset (software control)., err[bitslip][tap][DQ bit] at the current write bitslips (every bit at the…, The longest run of error-free taps: (start, length)., (window length, bitslip, window start) of lane m's best read bitslip in a scan. (+3 more)

### Community 68 - "ndarray"
Cohesion: 0.11
Nodes (23): _gelu(), f32(), _moe(), moe_route(), _norm(), ple_inputs(), _ple_records(), ndarray (+15 more)

### Community 69 - "gen_core.py"
Cohesion: 0.08
Nodes (39): litedram_common, litedram_core_controller, litedram_frontend_adapter, litedram_frontend_axi, litedram_init, litedram_modules, litedram_phy, litex_boards_platforms (+31 more)

### Community 70 - "csr_pipe_check.py"
Cohesion: 0.08
Nodes (23): functools, litedram_phy_dfi, migen_genlib_fsm, operator, Bank, check(), main(), Module (+15 more)

### Community 71 - "CompileError"
Cohesion: 0.02
Nodes (91): 3.2 The expert cache's replays, Bcast, _Buf, Builder, CompileError, Counter, LoopBlock, _Parts (+83 more)

### Community 72 - "FakeCsr"
Cohesion: 0.12
Nodes (8): csr_map(), FakeCsr, A PHY model for `selftest`: lane m reads back right only at its read bitslip…, LiteX csr.csv -> {name: (byte offset, 32-bit words)}., Bar0, Path, A board register of the fused image (BAR0 offset)., CSRs over /dev/xdma0_user: one 32-bit load / store per word (see board.py's…

### Community 73 - "Image"
Cohesion: 0.13
Nodes (11): Image, (programs, run_args): qwen3_step at a run-time position (compile_decode)., The decode loop on the device for bucket `blocks` (qwen3_step in it,…, Per-slice DRAM layout of a Qwen3 model. Every slice uses the same addresses. […, Bench, random_weights(), The model image with this run's RoPE tables in the I/O area., job = (layers, kind, rows, head, bw) -> cycles, instructions, imem flag. (+3 more)

### Community 74 - "synth.py"
Cohesion: 0.11
Nodes (29): main(), est_fmax(), Estimated fmax (MHz) from logic-only arrival (ns); inf for purely…, collisions(), congested(), parse_full(), parse_ooc(), parse_summary() (+21 more)

### Community 75 - "test_tiled.py"
Cohesion: 0.05
Nodes (65): check(), compile_tile(), compile_tile_run(), T rows fit the image and the configuration: the I/O area's rows (the logits,…, One program per slice: qwen3_tile over the image's I/O rows (img.rows >= T),…, tile_run's (programs, run_args): T rows of a prompt at a run-time position of…, _dkl(), _dram_but_scratch() (+57 more)

### Community 76 - "Spec"
Cohesion: 0.13
Nodes (9): _key(), The checkpoint layer of layer i., Layer i's V is its K projection (attention_k_eq_v, global layers)., A model of some of the checkpoint's layers (in order): each shared layer…, What decides a layer block's layout: attention kind, own K / V, MLP width, and…, Spec, _lfm2(), _qwen3() (+1 more)

### Community 77 - "ChatApp"
Cohesion: 0.13
Nodes (8): App, Changed, ChatApp, Run ask(text), or resume() for None, in the worker., Show the queued tokens. The interface thread's CPU time (drawing, and the…, Static, Submitted, work

### Community 78 - "dfii_q_check.py"
Cohesion: 0.11
Nodes (16): litedram_dfii, litex_soc_interconnect_csr, migen_sim, check(), main(), Module, dfii_q.PhaseInjector (the injected command a sys cycle after its CSR write)…, Side (+8 more)

### Community 79 - "Weights"
Cohesion: 0.08
Nodes (16): _job(), _job_init(), _job_matrix(), dict, One job: ("mat", tensor, selection, scale, format, D) -> the MXU rows and scale…, _job in a worker process, with the opentpu.qcache counts it made (the parent…, Results of the jobs, in order: in n worker processes (default…, A checkpoint tensor read by rows on demand (the PLE table: 262144 x 8960 bf16,… (+8 more)

### Community 80 - "qual.sh"
Cohesion: 0.17
Nodes (25): check_build(), diag(), ecc_each(), exact(), fail(), finish(), hexid(), klog_t() (+17 more)

### Community 81 - "Steps"
Cohesion: 0.06
Nodes (36): Requests at once, compile_step(), kind_of(), _mixed(), _offsets(), The run-time value(s) a program compiled at `base` with span n serves rows at:…, One program per slice: the batched step for rows [(slot, position)] of kinds;…, The engine's compile worker process: compile_step, assembled (one slice; with… (+28 more)

### Community 82 - ".kept_row"
Cohesion: 0.33
Nodes (4): ndarray, The residual row before Engine.pos, when the last prefill kept it (holds: a…, Engine.snapshot of the committed slot's states and windows; with the residual…, kept()

### Community 83 - "test_lens.py"
Cohesion: 0.11
Nodes (19): gzip, _json_default(), load(), Read a profile file (gzip or plain JSON); checks format and version., The app as one standalone HTML page with the profiles embedded., render(), _fields(), openTPU Lens: profile files, recording on the RTL and the ISA simulator, the… (+11 more)

### Community 84 - "progcache.py"
Cohesion: 0.09
Nodes (31): list, Program, A program's instructions (Builder.finish), with the run-time arguments it reads…, cache_dir(), clear(), enabled(), _evict(), fact() (+23 more)

### Community 85 - "_fake_w"
Cohesion: 0.07
Nodes (30): pick(), plain(), {kind: format} of the rules without a range (the first one of each kind)., fmt(kind, layer): the format of a weight of `kind` in checkpoint layer `layer`…, {kind: format} of a model whose layers share one layout (Qwen3, LFM2, Qwen3.5:…, The rules of a formats string (None: OTPU_FORMATS, else `default`): a list of…, The format of `kind` in checkpoint layer `layer`: the first ranged rule that…, resolver() (+22 more)

### Community 86 - "test_se_comp.py"
Cohesion: 0.14
Nodes (25): check(), _operands(), _program(), parametrize, SE v2's composite functions (rtl/vpu/otpu_se_comp.sv) on their own: EXP2,…, Every function alone, back to back at full rate: edge values and random words., EXP2's floor and i2f and LOG2's i2f(e) on their whole domains: every integer…, RECIP and RSQRT at every power of two and its neighbours (both signs: RECIP's… (+17 more)

### Community 87 - "Cal"
Cohesion: 0.12
Nodes (13): Cal, AutoCSR, Module, cal_ready / cal1_ready: set once the channel is calibrated, by the core's CPU…, CRG, idelay_ref(), OTPULiteDRAM4, Platform (+5 more)

### Community 88 - "run"
Cohesion: 0.09
Nodes (22): act_int8(), heads(), loop_cost(), main(), MTPHead, ngram_draft(), processed(), ndarray (+14 more)

### Community 89 - "cachesim.py"
Cohesion: 0.06
Nodes (52): 13.1 Bits, 13.2 Programs, 13.3 Cycles, 13.4 Routes, 13.5 Next, 13. The looped attention (2026-10-14), heapq, build() (+44 more)

### Community 90 - "Golden"
Cohesion: 0.07
Nodes (21): attention_drops(), drop_groups(), fake_quant(), Golden, mx_quant(), quant_parts(), x (a torch tensor) quantized in groups of g along its last axis by the device's…, x quantized as quant_parts and dequantized: q * s in fp32 (V's values times its… (+13 more)

### Community 91 - "bench_native.py"
Cohesion: 0.11
Nodes (15): litedram_core, litedram_phy_model, litex_gen_sim, clock(), driver(), DUT, MT41K256M8_tRFC160, Module (+7 more)

### Community 92 - "fastmux.py"
Cohesion: 0.09
Nodes (14): litedram_core_bandwidth, litedram_core_multiplexer, Multiplexer, AutoCSR, Module, LiteDRAM's multiplexer with three scheduling options (docs/litedram.md section…, litedram.core.multiplexer.Multiplexer (its name, so the netlist's names stay)…, # TODO: switch only after several cycles of ~read_available? (+6 more)

### Community 93 - "op_checks"
Cohesion: 0.20
Nodes (16): _chained(), _edge(), _fill1(), _gen_checks(), _mm(), op_checks(), _p(), One small program per instruction variant, for otpu-diag's ISA coverage (and… (+8 more)

### Community 94 - "main"
Cohesion: 0.15
Nodes (17): default_cfg(), is_4bit(), main(), Path, quiet(), quiet_file(), The card configuration prebuild uses without --cfg., A run with 4-bit weights to cache: a 4-bit WF or HF, "mix" (the model's mix of… (+9 more)

### Community 95 - "Spec"
Cohesion: 0.06
Nodes (38): emulated_logits(), _expert(), f32(), g1(), _l2norm(), _moe_reference(), mtp_reference(), g1() (+30 more)

### Community 96 - "build"
Cohesion: 0.13
Nodes (22): build(), build_dir(), build_top(), ndarray, Path, Run the RTL; returns (drams as uint8 arrays, tmems as uint32 arrays, stats).…, Run the RTL; returns (drams as uint8 arrays, tmems as uint32 arrays, stats).…, `verilator --version` (once per process); "" without Verilator. (+14 more)

### Community 97 - "test_qual_refs.py"
Cohesion: 0.10
Nodes (13): fake(), _pending(), fixture, skipif, tools/qual/refs.py: the reference cache key, the references (tokens past EOS,…, Every opentpu.host module that the hashed sources import (the reference's path)…, The xl prompt (XL_TOKENS at most) reaches bucket XL_BUCKET (Phi-4-mini's 12-row…, test_key_is_stable_and_format_specific() (+5 more)

### Community 98 - "test_isa.py"
Cohesion: 0.12
Nodes (22): f(), parametrize, ISA encoding and simulator semantics (directed tests)., A field that does not fit its bits is a ValueError (an assert would let python…, docs/isa.md QST: the data and scale ranges of one QST must not overlap., GATHER: the slices agree on dst = R[rb] + w2 (not on w2), and a slice's source…, docs/isa.md LOOP: a body must not end on an enclosing body's last instruction.…, MM, docs/isa.md: one exact integer per output, each group's products shifted by… (+14 more)

### Community 99 - "otpu_delay"
Cohesion: 0.17
Nodes (14): otpu_mx_lane, otpu_fp, otpu_mx_lane, otpu_fp, otpu_delay, otpu_fadd, otpu_fadd2, otpu_fmadd (+6 more)

### Community 100 - "FirmwareBuilder"
Cohesion: 0.14
Nodes (13): build_firmware(), FirmwareBuilder, LiteX's Builder with one step between the CSR map and the Verilog: `hook` (the…, The firmware for this core (csr.csv and sdram_init.py in `out`), into its…, main(), firmware(), sdram_init.py: the init sequence and the PHY settings, for the host and the…, sdram_init() (+5 more)

### Community 101 - "host/__init__.py"
Cohesion: 0.05
Nodes (53): bist(), csr(), csr_map(), describe(), dimms(), ecc(), ident(), main() (+45 more)

### Community 102 - "test_se_vpu.py"
Cohesion: 0.16
Nodes (18): _check(), _fills(), The stream engine's streams as their op lists (docs/stream.md 4.3 / 4.4): the…, GDN mode of the reference is the ISA simulator's DSTEP (RDOT, MUL, SUB, MUL,…, Normals with +-0, denormals (flushed), a few huge values and +-inf (fraction…, One stream on the hardware subset, as its op list: A = RDOT(S, k or a) (+0…, The fill steps (docs/stream.md 4.3), in the DMA's order or shuffled (the tail's…, reference() (+10 more)

### Community 103 - "chat_tui.py"
Cohesion: 0.09
Nodes (31): asyncio, _experts(), experts_short(), _meter(), _mib(), _rate(), otpu-chat's full-screen interface (Textual), in the style of Claude Code: one…, A streamed MoE's decode in the status line: " · 98% hit · 5.2 MB/tok". (+23 more)

### Community 104 - "openTPU"
Cohesion: 0.18
Nodes (24): Bit-exact ISA and RTL Agreement, openTPU Instruction Set, Per-layer Weight Quantization, On-card Decode Loop, LLM Benchmarks, YPCB-00338 Board Guide, ol Language and Compiler, Configuration Flash (+16 more)

### Community 105 - "main"
Cohesion: 0.12
Nodes (16): address_bits(), tag(), A unique 64-byte tag at offset 0 and at every power of two from 64 up; each tag…, main(), addr_of(), card_read(), card_write(), post_due() (+8 more)

### Community 106 - "test_batch_steps.py"
Cohesion: 0.07
Nodes (61): _engines(), single(), _prompts(), parametrize, Batched decode steps (opentpu/llm/batch.py) on the ISA simulator: an…, With IMEM for one row's program only, a step of three rows runs in three…, A program serves its rows' steps (the step word t) until a row reaches the end…, A prompt fed in feed runs (MCOLS tokens, no LM head; from a multiple of MCOLS… (+53 more)

### Community 107 - "test_autodecode.py"
Cohesion: 0.04
Nodes (75): (indices, logits / temperature in float64), the top_k largest in descending…, _top_k_f64(), f(), _gemma4_engines(), _on_rtl(), fixture, parametrize, The on-card decode loop's ISA (docs/isa.md): VOP ARGMAX, RLD and HALT CHAIN on… (+67 more)

### Community 108 - "refs.py"
Cohesion: 0.22
Nodes (20): cache_root(), compute(), env_key(), key(), main(), mem_available(), mem_db(), model_fingerprint() (+12 more)

### Community 109 - "RunVar"
Cohesion: 0.04
Nodes (46): 14.1 Bits, Loop, Hardware loop induction variable. `rcount`: a register whose value (read when…, A value known only when the program runs (the token's position, its id). An…, RunVar, Bucket, A sequence length known only at run time (one program for every position of a…, alloc() (+38 more)

### Community 110 - "bpi_image.py"
Cohesion: 0.11
Nodes (24): describe(), one(), flash_order(), Image, images(), load(), main(), parse() (+16 more)

### Community 111 - "smolvla.py"
Cohesion: 0.06
Nodes (49): 2. The numpy fp32 reference (`opentpu/llm/smolvla.py`), 3. The oracle (`tools/smolvla_hf.py`), 4. The registry (`opentpu/llm/__init__.py`), 7. What remains from here, 2. numpy fp32 참조 (`opentpu/llm/smolvla.py`), 3. 오라클 (`tools/smolvla_hf.py`), 6. 도구와 테스트, 7. 여기서 남은 것 (+41 more)

### Community 112 - "quantize_mxu"
Cohesion: 0.24
Nodes (14): quantize_mxu(), quant.quantize_mxu(W, fmt, D), from the cache when it holds the result., _entries(), parametrize, quantize_rows, the quantizer on PIECE elements' rows at a time, gives the whole…, An image built with its matrices quantized in worker processes (Batch:…, test_build_in_workers_is_the_serial_build(), test_cached_result_is_the_quantizers() (+6 more)

### Community 113 - "full"
Cohesion: 0.14
Nodes (18): full(), A winner whose second placement does not pass the rule is not accepted., Both hosts free: the two best candidates are built at once; the better one that…, The best build's confirmation fails: the next one that passed is confirmed…, A full build is cached by what the board build reads: the RTL files…, _run(), test_accept_fmax(), test_accept_fmax_area() (+10 more)

### Community 114 - "main"
Cohesion: 0.19
Nodes (14): alloc(), card_addr(), check(), host_info(), huge_kb(), main(), ndarray, Back-to-back h2c calls of n bytes from len(bufs) threads for `secs`: per-call… (+6 more)

### Community 115 - "Turn"
Cohesion: 0.11
Nodes (9): The numbers of one reply. Wall times are seconds from the submit; device…, The plain-mode summary: TTFT, prefill tok/s, decode tok/s, context., A streamed MoE's part of line(): the decode's slot hits and MB streamed a…, Session, From the worker: queue the token and schedule one flush if none is pending.…, Turn, _shot(), test_chat_tui_long_reply_in_parts_reads_the_same() (+1 more)

### Community 116 - "memtest.py"
Cohesion: 0.16
Nodes (17): bandwidth(), errors(), lane_text(), march(), _merge(), progress_line(), ndarray, random_blocks() (+9 more)

### Community 117 - ".n"
Cohesion: 0.08
Nodes (25): tap(), tap(), seq(), rows(), parametrize, The pooled prefill and both restores through BoardDram (the card's: the worker,…, The link's side of docs/offload.md 10.11, call by call: per request each…, BoardDram (the card's fast path: one-pass channel runs, a worker thread's DMA,… (+17 more)

### Community 118 - "LazyWeights"
Cohesion: 0.07
Nodes (19): finite(), LazyWeights, dict, ndarray, v, a tensor converted from a checkpoint, or a ValueError naming it when it…, The worker process: the decode program for `pos`, assembled (one slice)., load_weights' names over a checkpoint's safetensors files, each tensor read as…, Tensor k's i-th entry along its first axis (one expert of a fused expert… (+11 more)

### Community 119 - "_lfm2"
Cohesion: 0.13
Nodes (12): _down(), w(), _lfm2(), MoEIn, _qwen3(), _qwen35(), The QACT ranges of a down projection's input (its F chunks:…, qwen3.emulated_logits' layer i on the rows x [T, H] (wf: a weight's format). (+4 more)

### Community 120 - "test_i2c.py"
Cohesion: 0.16
Nodes (19): all_targets(), card(), fixture, The bit-banged I2C master (opentpu/host/i2c.py) against open-drain slave models…, run_dir(), test_arbitration_loss_backs_off_and_retries(), test_busy_and_stuck_lines(), test_clock_stretching() (+11 more)

### Community 121 - "test_offload.py"
Cohesion: 0.14
Nodes (19): _hw(), tools/offload/cachesim.py: the expert-cache policies and path (a)'s timing on…, Each layer's experts in the order they first appear (a warm cache holds them…, Token 1 misses (cache of 1 holding expert 0): the router, the request, the DMA…, One MoE layer, one expert per token: requests [T, 1, k]., k = 4 with one miss per layer on a slow link: computing the three it has while…, The next layer's experts named exactly, on a link fast enough to land them…, lfu_layer replays ExpertServer(policy="lfu"): the same misses token by token on… (+11 more)

### Community 122 - "test_waitw_rtl.py"
Cohesion: 0.12
Nodes (24): Round r of waitw_host: its data (size, word offset), flag beat, compare, poll…, WAITW on round p's flag, then the data to TMEM and back to W_RES, and the word…, waitw_host_program(), waitw_round(), _both(), _dram(), parametrize, WAITW on the RTL (otpu_dma, docs/isa.md "WAITW"): the DMA polls a DRAM word… (+16 more)

### Community 123 - "otpu_ld4"
Cohesion: 0.10
Nodes (26): otpu_ld4, otpu_ld4_StreamFifo, otpu_ld4_StreamFifoLowLatency, otpu_ld4_VexRiscv, otpu_litedram, otpu_selfcal_StreamFifo, otpu_selfcal_StreamFifoLowLatency, otpu_selfcal_VexRiscv (+18 more)

### Community 124 - "test_fp.py"
Cohesion: 0.08
Nodes (27): _binade(), _full(), RTL fp32 package vs the Python bit-exact model (and the model vs float64 math)., (op, a, b) with op 0 add, 1 sub, whose exact result is a zero or flushes to…, Random fp32 values spanning many exponents plus edge cases., Random fp32 words over every exponent field (0..254, and inf), never NaN., add / sub against the host's IEEE 754 binary32 adder (roundTiesToEven) with the…, recip and rsqrt within 2e-7 of the exact value for every exponent field,… (+19 more)

### Community 125 - "otpu_vpu"
Cohesion: 0.09
Nodes (7): a, d, fabs, otpu_vpu, otpu_fp, otpu_pkg, u_a

### Community 126 - "test_waits.py"
Cohesion: 0.06
Nodes (61): _board(), k(), _ooo_program(), _prog(), parametrize, _random_prog(), opentpu.waits: the compiler's wait entries for otpu_seq WAITC (docs/isa.md…, The counts computed without the run's argument (a loop count) cover each… (+53 more)

### Community 127 - "fw.py"
Cohesion: 0.18
Nodes (15): config(), header(), host(), main(), The RV32I image (VexRiscv minimal: no M, no C): out/selfcal.bin, loaded at 0…, The image as the memory's 32-bit words (little-endian), zero-filled to its size., The firmware for this machine (SELFCAL_HOST: every access a callback), a shared…, The calibration CPU's firmware (tools/litedram/calcpu.py, docs/litedram.md… (+7 more)

### Community 128 - "test_rules_reject"
Cohesion: 0.67
Nodes (3): parametrize, Malformed items are refused, and so are ranges that would cover nothing or…, test_rules_reject()

### Community 129 - "power.py"
Cohesion: 0.16
Nodes (15): estimate(), load(), main(), _num(), parse_report(), Power: Vivado's report_power -> power.json, and otpu-smi's estimate from it.…, report_power output (text, or -format xml) -> the power.json dict., power.json, or None when absent / unreadable / another format. (+7 more)

### Community 130 - "Profiler"
Cohesion: 0.20
Nodes (5): Profiler, w(), Time transport method t.name as operation `op`; after(args, result) runs last., Per-token accounting. `stack` holds the host step being run (the innermost…, Time owner.name as host step `item`.

### Community 131 - ".build"
Cohesion: 0.11
Nodes (24): put(), put_parts(), put_q(), rows(), DRAM images (one per slice) with every weight quantized in place, KV cache and…, q(), gen_build(), The row 1 logits' padding: -inf after this slice's rows to a whole block (as… (+16 more)

### Community 132 - "test_target.py"
Cohesion: 0.04
Nodes (50): check_fits(), check_hash(), check_numerics(), Raise ConfigMismatch unless the bitstream has the MX numerics (CAPS bit29: MM's…, Raise ConfigMismatch when the bitstream's CFG_HASH (register map 4) is not this…, Raise ConfigMismatch unless programs compiled for `cfg` run on the device…, _hash_without_numerics(), _make_rtl() (+42 more)

### Community 133 - "card"
Cohesion: 0.15
Nodes (16): table(), cap(), card(), compare(), mark_queued(), load(), one(), prompt_runs_taken() (+8 more)

### Community 134 - "_attention_rows"
Cohesion: 0.06
Nodes (58): Each 2 x 2 window's 4 queries against its 4 keys, every head (or `heads`);…, Append rows k, v ([n, d], d the padded head) at token t (static, loop-dependent…, vit_append(), vit_window_attend(), group(), stretch(), block_size(), mxu_columns() (+50 more)

### Community 135 - "mx_formats.py"
Cohesion: 0.06
Nodes (55): multiprocessing, The MoE block beside every layer's MLP (moe.moe_ffn): HF's softmax over the…, _attend(), bytes_by_kind(), check(), dequant(), emulate(), emulate_g4() (+47 more)

### Community 136 - "Profile"
Cohesion: 0.20
Nodes (6): Profile, Lower bound on cycles from the DRAM ports (and the MXU, which shares their…, Cycles each unit had an instruction in flight (union of intervals)., Useful multiply-accumulates: every MM does M x N x KB*D., Where the MXU was not consuming: before its first MM could consume, after its…, Split the run into phases: phase_of(rec) names the phase of each instruction;…

### Community 137 - "otpu_mem_ch"
Cohesion: 0.11
Nodes (14): a_wacc_s1, a_wb, end, otpu_native_sys, otpu_afifo, otpu_axi_slice, otpu_axi_split2, otpu_dma_split (+6 more)

### Community 138 - "test_chatmoe.py"
Cohesion: 0.06
Nodes (51): runpy, _checkpoint(), ckpt(), formats(), _greedy_chat(), _moe_card(), _pack_pool(), fixture (+43 more)

### Community 139 - "test_setup_pcie.py"
Cohesion: 0.33
Nodes (12): fake_sysfs(), power(), parametrize, Path, setup_pcie.sh --rescan's link recovery (opentpu/host/pcie/relink.sh) on a fake…, run(), test_a_card_that_never_comes_back(), test_a_port_that_retrains_by_itself_is_not_touched() (+4 more)

### Community 140 - "Lens floorplan: TPU execution and data-movement diagram"
Cohesion: 0.23
Nodes (13): ACT RAM, AXI ports: chunk and word inputs, Collective, Control (host): PCIe regs and loader, DMA, DRAM channels, Lens floorplan: TPU execution and data-movement diagram, MXU: matrix multiply unit (+5 more)

### Community 141 - ".__init__"
Cohesion: 0.06
Nodes (28): Images (MiniCPM-V), The API, Streamed runs may fill their logits region themselves (qwen3.fill_logits: an…, Staged vision: (the pool's entries past the experts, their key: moe.pool_key's…, checkpoint_id(), pool_key(), quant_source(), The quantizer's code an expert's bytes depend on: quant.py and fp32.py (int8x's… (+20 more)

### Community 142 - "WriteClocks"
Cohesion: 0.27
Nodes (5): A channel's write clock MMCM (ld_test.WriteClocks, CSRs wclk_*): CLKOUT3 / 4…, CLKOUT<out>'s static phase, 1/8 VCO periods., The register reading on the configured MMCM: group 0's DQS is 90 deg (4) after…, Group 1's offset from group 0, 1/8 VCO periods., WriteClocks

### Community 143 - "relink.sh"
Cohesion: 0.28
Nodes (11): card_ports(), hold_ports(), port_of(), release_ports(), relink(), relink_cleanup(), remove_dev(), rescan_bus() (+3 more)

### Community 144 - "record"
Cohesion: 0.40
Nodes (5): Run one workload and return its profile dict., record(), fixture, rtl_prof(), test_isa_profile()

### Community 145 - "isa_data"
Cohesion: 0.22
Nodes (10): board_data(), _config(), isa_data(), _programs(), An ISA-simulator run: the executed instruction stream (with loops unrolled) and…, Counters read from the card after a run (opentpu.host.board Board.run)., _rel(), _Sources (+2 more)

### Community 146 - "streamed.py"
Cohesion: 0.05
Nodes (47): 14.2 Co-simulated, 14. MoE expert-major runs in tiles (2026-10-14), A program's assembled words (uint32) with its run_args, as Program keeps them…, words (any words; a Words keeps its entries unless `waits` replaces them)., Words, check_pool(), default_pool(), defaults() (+39 more)

### Community 147 - "test_waitw.py"
Cohesion: 0.24
Nodes (11): _machine(), WAITW (docs/isa.md): the ISA simulator's execution and its host hook., Slice 0 waits on its flag; slice 1 runs a longer program first: the host is…, test_ge_is_a_signed_difference_and_the_mask_applies(), test_holds_at_once_without_the_host(), test_no_host_or_no_progress_is_the_timeout(), test_the_host_acts_only_when_no_slice_can_run(), host() (+3 more)

### Community 148 - "emulate"
Cohesion: 0.24
Nodes (12): emulate(), fmt_of(), get(), padq(), wq(), main(), on_rows(), _moe() (+4 more)

### Community 149 - "AXITraffic"
Cohesion: 0.18
Nodes (8): AXITraffic, CRG, LiteXModule, SoCCore, Keeps a native port busy: reads and writes from an LFSR, read data folded to…, Keeps an AXI slave busy with 16-beat INCR bursts (LFSR data), read data folded…, Top, Traffic

### Community 150 - "Reply"
Cohesion: 0.13
Nodes (8): ComposeResult, Horizontal, An assistant turn: the accent bullet, the Markdown indented beside it. The…, Start the next part (awaitable: mounted)., No margin above a part's first block (beside the bullet, or after the part…, Where in `delta` the next part should start (None: not in it): past PART_BLOCKS…, Reply, test_chat_tui_reply_parts_split_at_whole_blocks()

### Community 151 - "VisionReference"
Cohesion: 0.06
Nodes (41): 5. The card's tensor placement plan (`Spec.placement` / `Placement`), 6. The tools and tests, 5. 카드의 텐서 배치 계획 (`Spec.placement` / `Placement`), A crop's K / V scratch: KVDesc's layout with V^T untiled (rows `cap` tokens…, VitKV, canonical(), from_hf_shape(), Placement (+33 more)

### Community 152 - "Target"
Cohesion: 0.07
Nodes (18): card_buses(), eeprom(), Glitch, lm73(), OpenDrainBus, pmbus(), Open-drain I2C bus models for FakeTransport (tests, otpu-i2c --fake): slave…, An LM73: temperature (0x00, big endian, 1 C = 128), configuration, limits, ID… (+10 more)

### Community 153 - "Spec"
Cohesion: 0.05
Nodes (38): 1. The checkpoints, 1. 체크포인트, 4. 레지스트리 (`opentpu/llm/__init__.py`), default_cfg(), hf_snapshot(), Path, A Hugging Face checkpoint's name ("org/model") to the hub cache's newest…, SmolVLA's shapes, as lerobot's SmolVLAConfig and the VLM's text config name… (+30 more)

### Community 154 - "test_mx.py"
Cohesion: 0.08
Nodes (44): 9. The RTL (branch `mx-rtl-prod`, 2026-10-12), _amax(), _f(), _offset(), parametrize, The MX MXU (docs/isa.md "MM", "Weight formats", "Quantization";…, MM's outputs from the definition, scalar Python integers: act [R, KB, D] int,…, PAIR sums the same integer: a 4-bit MM gives the same bits with and without it. (+36 more)

### Community 155 - "test_writes_during_a_run_move_run_h2c_per_call"
Cohesion: 0.18
Nodes (6): MemTransport, Two channel memories in RAM and the identity registers (CAPS: CHASH or not):…, While a run is in flight (Board.start .. wait) a transport with run_h2c…, test_writes_during_a_run_move_run_h2c_per_call(), __init__(), mem_write()

### Community 156 - "Image"
Cohesion: 0.05
Nodes (29): _Counting, Image, Policy, The text stack's prefix run on the card: the host's prefix rows…, The policy on the card: one observation in, a chunk of actions out…, One camera's pixels (uint8 or fp32 [0, 1]) to the tower's patch rows (a square…, A backend the engine's stats count: everything passes through, the runs'…, SmolVLA's card DRAM image (one slice): the fused checkpoint's tensors (`W`,… (+21 more)

### Community 157 - "main"
Cohesion: 0.18
Nodes (5): main(), first(), result(), run_generate(), timed_pick()

### Community 158 - "project"
Cohesion: 0.67
Nodes (4): project(), pass_cyc(), step(), Full-model projections from the MLP measurements (bw: DRAM efficiency factor).…

### Community 159 - "Sim"
Cohesion: 0.10
Nodes (12): 4. The DDR4 memory core (`boards/bcu1525/litedram/`), tb(), hold_test(), main(), csr: the model (ddrcal's w / r on names) behind the CPU's window., Cycles per firmware function since the last call (the last fetched word's)., Run until selfcal_state says done (polled by the host every `chunk` cycles)., A new firmware without a new bitstream: the same source built with another… (+4 more)

### Community 160 - "mtp_decode.py"
Cohesion: 0.09
Nodes (29): An expert's bytes (the card's slot format) in the split pool format., to_split(), ExpertFormat, One expert in its slot: W_gate, W_up [F, H] (rows, then their scale rows) and…, card_summary(), _close(), main(), _plain_card() (+21 more)

### Community 161 - "tourney/report.py"
Cohesion: 0.27
Nodes (11): _f(), load(), main(), model_summary(), model_table(), plot(), Path, Tournament report: per-slot table, acceptance and cost per model, progress… (+3 more)

### Community 162 - "test_smolvla_policy.py"
Cohesion: 0.06
Nodes (31): load_weights(), PolicyEngine, prepare_images(), ndarray, lerobot's resize_with_pad (policies/common/vla_utils.py, the smolvla/xvla…, The policy's prepare_images: each camera's pixels ([b, c, h, w] or [c, h, w];…, The policy's engine on a backend (the ISA simulator's or the board's): the…, One action of the observation (lerobot's select_action): the queue's head, the… (+23 more)

### Community 163 - "otpu_dma"
Cohesion: 0.13
Nodes (9): else, logic, otpu_tech_asic, otpu_dma, otpu_pkg, otpu_ram_1r1w, otpu_ram_tiled, otpu_ram_tiled_dp (+1 more)

### Community 164 - "Weights"
Cohesion: 0.22
Nodes (5): Mapping, Path, The tensors of a HF safetensors checkpoint, read and converted to fp32 numpy…, Phi-3's fused projections also under the names of separate ones: qkv_proj's…, Weights

### Community 165 - "test_smolvla_text.py"
Cohesion: 0.07
Nodes (39): euler(), lerobot's create_sinusoidal_pos_embedding: the periods `min_period *…, lerobot's euler_integrate under NOISE_AT_ONE without RTC: `dt = -1/steps`, the…, SmolVLM2's SigLIP tower and connector, as its vision_config and the model's…, time_embedding(), VisionSpec, The action expert's denoising on the card (Expert: the suffix's embedding, its…, The bicmol policy's expert (720 wide, 15 heads / 5 KV of 64, 16 layers, a… (+31 more)

### Community 166 - "_Child"
Cohesion: 0.20
Nodes (7): answer(), _Child, A run's build process for prebuild.main: done after `steps` polls; `during(n)`…, The quiet file (~/otpu-build/QUIET with a live pid: a session measures host-…, test_prebuild_keeps_quiet_while_a_session_measures(), go_quiet(), later()

### Community 167 - "reference_logits"
Cohesion: 0.15
Nodes (11): norm(), _moe_reference(), _norm(), ndarray, fp32 numpy forward of the whole sequence (causal); returns logits [T, vocab]., The routed experts' sum for the rows of h [T, H] (fp32, Hugging Face's math)., Global expert g (MoE layer g // E, expert g % E) in its slot's bytes., The host's expert server on the backend's DRAM (moe.serve). (+3 more)

### Community 168 - "cmd_em"
Cohesion: 0.07
Nodes (40): cfg_of(), cmd_em(), cmd_expert(), cmd_layer(), cmd_mtp(), cmd_rows(), cosim(), em_bytes() (+32 more)

### Community 169 - "otpu_slice"
Cohesion: 0.09
Nodes (18): otpu_actram, otpu_native_dram, otpu_seq, otpu_tmem, otpu_asic_top, otpu_pkg, otpu_board, otpu_xr (+10 more)

### Community 170 - "target.py"
Cohesion: 0.09
Nodes (33): The CFG_* registers of the current target's build with these VERSION / CAPS…, _target_cfg(), arch_hash(), build_config(), by_platform(), config(), _config_fields(), current() (+25 more)

### Community 172 - "test_lfm2_moe.py"
Cohesion: 0.05
Nodes (49): Round r of waitw_tag: the record's address (a 128-byte chunk anywhere in 32…, waitw_tag_round(), BeatLink, _holds(), The engine's expert server's memory, and its machine's WAITW host (the engine…, As BoardDram's: then (the request's answer) after the expert's first fifth…, Every slice waits: land one beat at a time until a waiting WAITW holds; with…, _cos() (+41 more)

### Community 173 - "_FileCard"
Cohesion: 0.18
Nodes (5): _FileCard, Three threads, alternating channels, on a sparse file: each thread's region of…, XdmaTransport's surface that h2c_sweep uses, on a sparse file., test_points_write_every_call_where_its_channel_says_and_the_check_reads_it_back(), test_the_sweep_runs_its_grid_and_writes_its_json()

### Community 174 - "Config"
Cohesion: 0.04
Nodes (67): D1. Target files, D2. `opentpu/target.py`, the one loader, D4. RTL layout, D5. Memories that an ASIC can build, D6. ASIC flow, D7. Size-general compiler, D8. BCU1525, Decisions (+59 more)

### Community 175 - "_unit_run"
Cohesion: 0.18
Nodes (11): ooc(), A unit round's winner is committed onto tourney/unit/<comp>, its OOC result…, A run removes the worktrees (and slot branches) an earlier run of the same…, --replay: a logged slot's saved patch in place of the agents, its hypothesis…, test_accept_unit(), test_leftover_worktrees(), test_replay_applies_a_logged_patch(), test_unit_objective_names() (+3 more)

### Community 176 - "Server"
Cohesion: 0.08
Nodes (19): APIError, _content(), _parts(), Exception, Sampling, A message's content for a model that takes images: its text and image parts in…, The API over a scheduler.Worker: requests parsed, rendered, submitted;…, images: the messages' images (minicpmv.ImageInput, in order): each one's… (+11 more)

### Community 177 - "FP4 two-level weight format"
Cohesion: 0.20
Nodes (10): FP4 two-level weight format, LFM2.5-230M, MXFP4, Matrix multiply unit, NVFP4, Qwen3-0.6B, Qwen3.5-0.8B, 256-byte-per-cycle path (+2 more)

### Community 178 - "IsaCard"
Cohesion: 0.19
Nodes (7): IsaCard, A fake card that computes: RUN runs the loaded program on the ISA simulator…, A held run starts its timeline now., The card's streamed decode where the programs fill their logits themselves…, test_tiny_streamed_decode_under_compile_contention(), reg_read(), reg_write()

### Community 179 - "Tiled prefill: more rows per weight pass, and the same machinery for MoE and many users"
Cohesion: 0.05
Nodes (39): 0. Short answer, 10.1 What runs tiled, 10.2 Correctness, 10.3 Rows a tile holds, 10.4 Measured (RTL co-simulation, the card's memory path), 10.5 ACT_ROWS 16, 10.6 Next, 10. In the engine (2026-10-12) (+31 more)

### Community 180 - "router_trace.py"
Cohesion: 0.24
Nodes (12): _hs(), layers_of(), main(), norm_of(), post_router(), route(), pre_layer(), ranked() (+4 more)

### Community 181 - "f"
Cohesion: 0.23
Nodes (14): f(), begun(), g(), ended(), g(), g(), first(), _get() (+6 more)

### Community 182 - "loadcal.py"
Cohesion: 0.08
Nodes (39): _bist(), bist_write(), calibrated(), calibrated_slips(), _calibration(), center(), back(), choose() (+31 more)

### Community 183 - "Detok"
Cohesion: 0.25
Nodes (5): Detok, Incremental detokenization: add(token) -> the text it adds to the reply. Each…, ids: the reply so far (resume), already shown., Chat's incremental detokenization: the deltas add up to decode(all tokens),…, test_detok_streams_the_text_of_a_full_decode()

### Community 184 - "_entry"
Cohesion: 0.14
Nodes (19): cache_dir(), _cached(), _entry(), _evict(), _load(), _lookup(), ndarray, Path (+11 more)

### Community 185 - "_repo"
Cohesion: 0.22
Nodes (8): forever.sh with another objective and its own control files (a second loop…, _repo(), test_directives_sandbox(), test_forever_objective_and_control_files(), test_sandbox_accepts_allowed_change(), test_sandbox_rejects(), test_tree_id_includes_uncommitted(), test_xdc_guard()

### Community 186 - "memch_test.py"
Cohesion: 0.14
Nodes (17): concurrent_futures, keep(), odd(), k(), build(), fmt(), main(), Path (+9 more)

### Community 187 - "run_sim"
Cohesion: 0.25
Nodes (8): CompletedProcess, subprocess.run(cmd, capture_output=True, text=True, timeout=timeout) for a…, run_sim(), A simulator's process group, killed on SIGTERM / SIGHUP (rtlsim.run_sim)., track(), untrack(), rtlsim.run_sim: a simulator whose Python parent is killed (SIGKILL: no finally,…, test_simulator_child_dies_with_its_parent()

### Community 188 - "pieces.py"
Cohesion: 0.07
Nodes (24): head(), prime(), _Head, Online-softmax state of one KV head's query group., bind(), flush(), Layout, pack() (+16 more)

### Community 189 - "scoreboard.py"
Cohesion: 0.09
Nodes (35): board(), compare(), cosim_report(), _f(), _family_kappa(), fit(), _gmean(), hw_from_args() (+27 more)

### Community 190 - "to_data"
Cohesion: 0.36
Nodes (8): _loc(), _losses(), notes(), _pct(), Everything the app needs about one RTL-traced run, as plain JSON., Bottleneck analysis in plain sentences, most important first., to_data(), buckets()

### Community 191 - "serve_bench.py"
Cohesion: 0.11
Nodes (27): statistics, _all(), arrivals(), run(), Client, conversation(), correctness(), run() (+19 more)

### Community 192 - "otpu_mxu"
Cohesion: 0.20
Nodes (3): otpu_mxu, otpu_pkg, wire

### Community 193 - "otpu_top"
Cohesion: 0.40
Nodes (3): otpu_top, otpu_pkg, tb_top

### Community 194 - "test_skip_summary.py"
Cohesion: 0.39
Nodes (7): pytest_terminal_summary(), The skipped tests' reasons with their counts, the most frequent first., A gate's skips by reason (a missing checkpoint, no Verilator, a slow test,…, skip_reasons(), The gates' skips by reason (conftest.pytest_terminal_summary): a missing…, _skip(), test_skips_by_reason()

### Community 195 - "Results"
Cohesion: 0.11
Nodes (14): Before: the previous card point (2026-10-11), Critical paths, Open problems, Results, The card: release r2, The card's boundary registers and the grant copies (r3, r4), The card's clock and paths (ACT_ROWS 8, the TMEM in the corner, after CTS), The card's floorplan: the MXU by its columns (+6 more)

### Community 196 - ".__new__"
Cohesion: 0.43
Nodes (7): _apply(), __init__(), _logical(), mem_read(), mem_write(), reg_read(), reg_write()

### Community 197 - "FakeEngine"
Cohesion: 0.29
Nodes (4): FakeEngine, _logits(), prefill / step / generate_card over seeded logits; `off` = {position: ulps}…, test_a_reference_is_ntok_tokens_past_eos_and_every_logits_digest()

### Community 198 - "hf_reference.sh"
Cohesion: 0.32
Nodes (7): disk(), mem(), MKL_NUM_THREADS, OMP_NUM_THREADS, PATH, PYTHONPATH, hf_reference.sh script

### Community 199 - "_model"
Cohesion: 0.08
Nodes (31): _bits(), _common(), _model(), parametrize, _QwenTok, A context rolled back (to the common prefix, or a stateful model's snapshot at…, Every slice's state regions (DeltaNet states and windows) equal., One token per character (its code point), and a template shaped as Qwen3's:… (+23 more)

### Community 200 - "Gated DeltaNet"
Cohesion: 0.29
Nodes (7): Gated DeltaNet, Gated attention, LOG2, OUTER, RDOT, TMEM, Vector processing unit

### Community 201 - "Request"
Cohesion: 0.11
Nodes (18): r(), The text deltas as they come; ends when the request does., End the worker (requests in flight aborted); persist: the device's context and…, Another request waits for the device (no lock: polled while the card runs)., The token ids of r's keys (its images' tokens: the image token)., The device's decode loop picks r's tokens (greedy, or a sampling it takes)., Feed r's prompt from r.fed on. When the device's loop picks r's tokens, all but…, _prefill with the MTP decoder: the whole prompt through MTPDecoder.prefill… (+10 more)

### Community 202 - "build"
Cohesion: 0.08
Nodes (34): _attrs(), build(), _build_s(), _bytes(), cache_dir(), checkpoint(), _evict(), key() (+26 more)

### Community 203 - "dataflow.py"
Cohesion: 0.10
Nodes (31): post(), _beats(), dram_rows(), flows(), fuse_apply(), fused_ports(), label(), opkey() (+23 more)

### Community 204 - "Spec"
Cohesion: 0.07
Nodes (21): Each layer's kind, and for a MoE model whether it is a MoE layer (what the plan…, Spec, The checkpoint's generation_config.json when it samples (Hugging Face's…, A default top-k above the device sampler's 64 (generate.K_MAX), or none (0),…, The float32 top-k (block-max prefilter) gives the picks of the float64…, test_chat_sampling_clamps_a_default_top_k_to_the_cards(), test_chat_sampling_defaults_from_generation_config(), test_chat_sampling_defaults_per_model_and_repetition_penalty() (+13 more)

### Community 205 - "ContextIO"
Cohesion: 0.09
Nodes (17): _batches(), ContextIO, Layout, ndarray, The state regions of the DeltaNet states' `slot` (an MTP image's: two; the same…, Page i's regions holding its first m positions (default all P): rows m at a…, A page's bytes, every slice's (m positions)., The pages (index, positions) holding a context of n tokens. (+9 more)

### Community 209 - "Trace"
Cohesion: 0.29
Nodes (4): A CSR space (FakeBoard) whose writes are logged as (name, value)., ddrcal.calibrate_channel on each channel in `mask`, as memcal.ensure runs them:…, reference(), Trace

### Community 210 - "dn_chunk.py"
Cohesion: 0.09
Nodes (30): check(), _hi_d(), _hi_t(), main(), mm(), _mm(), _mm_d(), _mm_t() (+22 more)

### Community 211 - "VisionImage"
Cohesion: 0.09
Nodes (15): The vision tower's and projector's part of a MiniCPM-V image in one slice's…, The weights' MXU formats by kind: "int8" (every kind), or "kind=fmt,..." over…, Staged pieces: the addresses a piece may be at (the slot region's), RLD's bound., Every piece in the table's order: (key, Layout, piece index), key ("l", layer,…, Encoder layer li's weights (li an int or a run-time value; vs.layers: the…, The window merger's MLP ("wm") or the projector's ("proj") for vit_merge., The phases' `v`: the work area, the embedding's weights, the post norm., The pieces (pieces() indices) the programs read: all but the window merger's… (+7 more)

### Community 212 - "reference.sh"
Cohesion: 0.33
Nodes (6): mem(), MKL_NUM_THREADS, OMP_NUM_THREADS, PATH, PYTHONPATH, reference.sh script

### Community 213 - "ypcb-00338/run_vivado.sh"
Cohesion: 0.22
Nodes (9): COLL_GATHER, OTPU_FAST, OTPU_IP_CACHE, OTPU_SEQ_WC_GEN, PCIE_GEN, run(), run_vivado.sh script, TMEM_WORDS (+1 more)

### Community 214 - "openTPU SMI chat screenshot"
Cohesion: 0.33
Nodes (6): openTPU SMI chat screenshot, Chat response about Rome, Device and runtime telemetry, LFM2.5-2.3B model, openTPU SMI device monitor, Chat terminal commands

### Community 215 - "BatchWorker"
Cohesion: 0.12
Nodes (11): BatchWorker, r into a free slot, its prompt's longest prefix in place., One feed run of r's prompt (up to MCOLS tokens, to the next multiple of it);…, The decode rows (slot, position) and kinds of the step k iterations on, as far…, Compile ahead this iteration's and the next one's steps when their rows differ…, The request's sampling on the device: None (greedy) or a generate.Sampling…, The requests that decode this step, in slot order (a row set's program key)., The step's rows, tokens and uniforms (each slot's sampling set on its first). (+3 more)

### Community 216 - "test_scoreboard.py"
Cohesion: 0.07
Nodes (11): scoreboard, fixture, parametrize, The workload scoreboard (tools/scoreboard.py): the model reproduces the card's…, The decode bytes a token, from the shapes alone (Gemma 4 left out: its card…, A DeltaNet layer's further rows expose part of their VOPs with their DSTEPs,…, rows(), test_a_bigger_unit_is_never_slower() (+3 more)

### Community 217 - "test_smolvla_tower.py"
Cohesion: 0.09
Nodes (21): The SigLIP tower's and the connector's runs on the card (kernels/vit.py's…, The phases' `v`: the work area, the embedding's weights, the post norm., Encoder layer li's weights (its LayerNorm biases folded into the linears' at…, One crop of N patches: ({phase: (program, run_args)}, the runs in order). A…, The host's rows of a full grid's crop: its patch rows padded to the card's K…, One crop through the tower and the connector on `backend` (a qwen3 backend:…, Vision, tr() (+13 more)

### Community 218 - "route"
Cohesion: 0.22
Nodes (7): 2. The language model against qwen35-35b, gemma_router(), ndarray, The slot's bytes for W_gate, W_up [F0, H] and W_down [H, F0] (float)., Gemma 4's router [E, H] on the residual's unit RMSNorm (moe_ffn's input):…, The model's choice for one token's router logits [E]: (ids in the device's…, route()

### Community 219 - "test_serve_api.py"
Cohesion: 0.12
Nodes (22): http_client, _call(), otpu-serve's HTTP API (opentpu/serve/api.py) end to end: a tiny Qwen3 on the…, 64 clients connecting at the same moment are all served (the listen backlog)., Four clients' two-turn conversations at once: every reply is the engine's…, SGLang's /generate: input_ids or text (one, or a list), sampling_params,…, A character tokenizer for the tiny model's 1000 ids: id = code point mod 1000…, serve_bench.wait_up (the sessions' wait for otpu-serve): a 503 "warming" is a… (+14 more)

### Community 220 - "_peak"
Cohesion: 0.33
Nodes (5): _peak(), Two threads see room for one more job; the start lock makes the second re-count…, test_acquire_serializes_starts(), worker(), test_test_slots_cap_concurrency()

### Community 221 - "Worker"
Cohesion: 0.11
Nodes (11): The device's thread: Worker(engine, tokenizer, ...).start(); submit(request).…, Forget the saved contexts and the device's (the next request starts from what…, The engine's per-run stats, the last STATS_KEEP (a server runs for days;…, New requests first (up to max_running running), then the running ones in turn., The device's context into the store (what the store lacks of it). MTP: a…, Make the device's context r's: a running request's own (as it left it), or for…, A new context: the decoder's committed slot 0, nothing pending., The device's context restored from entry e (its state in slot 0): r's own (its… (+3 more)

### Community 222 - "session16.sh"
Cohesion: 0.60
Nodes (5): bad(), pf(), run(), session16.sh script, stop()

### Community 223 - "session17.sh"
Cohesion: 0.60
Nodes (5): bad(), lfm_gone(), run(), session17.sh script, stop()

### Community 224 - "Progress chart image"
Cohesion: 0.33
Nodes (6): Area-equivalent metric: one green point near 1303; dashed line near 1815, Green candidate marked accepted, Estimated fmax: one green point near 128 MHz; dashed line near 74 MHz, Progress chart image, Grey means no gain; red or black means broken with no metrics, Chronological slot axis; visible point at slot 0

### Community 225 - "Scoreboard concurrency"
Cohesion: 0.40
Nodes (5): DMA, MXU, Quantizer, Scoreboard concurrency, TMEM

### Community 226 - "Architecture tournament"
Cohesion: 0.40
Nodes (5): Component tournaments, Tournament accept rule, Architecture tournament, Vivado remote evaluator, Yosys evaluator

### Community 227 - "Stream engine"
Cohesion: 0.40
Nodes (5): DMA stream mover, DSTEP, Stream engine, STREAM instruction, MXU attention decode

### Community 228 - "sampler"
Cohesion: 0.12
Nodes (13): ndarray, _top_k_f64 without converting or selecting over the whole vocabulary, or None…, The distinct token ids of a context list that only grows (Chat.fed), kept up to…, pick(logits, context) -> token id. The repetition penalty (as Hugging Face's)…, sampler(), _block_max(), feed(), result() (+5 more)

### Community 230 - "tb_se_comp"
Cohesion: 0.40
Nodes (4): otpu_se_comp, otpu_fp, otpu_pkg, tb_se_comp

### Community 234 - "LedgerSlice"
Cohesion: 0.21
Nodes (7): LedgerSlice, post(), ndarray, The beats of runs of nbytes from each start., isasim.Slice with the counters (module docstring)., The lives of words u end (overwritten): into uses., _span_beats()

### Community 235 - "test_acquire_takes_hosts_in_order"
Cohesion: 0.40
Nodes (4): The first host with room wins; a full first host sends the job to the second;…, test_acquire_takes_hosts_in_order(), down(), test_free_slots()

### Community 237 - "card_session.sh"
Cohesion: 0.60
Nodes (3): log(), production(), card_session.sh script

### Community 239 - "env.sh"
Cohesion: 0.40
Nodes (3): PATH, PYTHONPATH, env.sh script

### Community 240 - "g2check.sh"
Cohesion: 0.70
Nodes (4): bad(), run(), g2check.sh script, stop()

### Community 241 - "session12.sh"
Cohesion: 0.70
Nodes (4): bad(), run(), session12.sh script, stop()

### Community 242 - "session13.sh"
Cohesion: 0.70
Nodes (4): bad(), run(), session13.sh script, stop()

### Community 243 - "session14.sh"
Cohesion: 0.70
Nodes (4): bad(), run(), session14.sh script, stop()

### Community 244 - "session15.sh"
Cohesion: 0.70
Nodes (4): bad(), run(), session15.sh script, stop()

### Community 245 - "Roman Empire"
Cohesion: 0.40
Nodes (5): Augustan Principate, Octavian, Roman Empire, Roman Republic, Western Roman Empire

### Community 246 - "forever.sh"
Cohesion: 0.60
Nodes (3): comps(), round(), forever.sh script

### Community 247 - "HW"
Cohesion: 0.13
Nodes (23): batch(), bound(), bounds(), decode(), HW, prefill(), prefill_rows(), What binds each workload: the units' shares of the time averaged over the… (+15 more)

### Community 248 - "vpu_hack.py"
Cohesion: 0.14
Nodes (26): 2. Method, apply(), _comp1(), compile_case(), cosim_case(), _half(), inventory(), issue_cycles() (+18 more)

### Community 249 - "key"
Cohesion: 0.33
Nodes (6): key(), What decides the quantizer's output besides its arguments: the MXU's numerics…, The cache key of quantize_mxu(W, fmt, D)., _source(), _entry(), test_key_follows_content_format_d_and_numerics()

### Community 250 - "MCOLS=4 placement congestion"
Cohesion: 0.50
Nodes (4): AXI memory routing congestion, MCOLS=4 placement congestion, MCOLS=4 placement congestion, MCOLS=4 placement congestion

### Community 253 - "tb_axil_iso"
Cohesion: 0.50
Nodes (3): tb_axil_iso, mfail, sfail

### Community 255 - "chatmoe.py"
Cohesion: 0.11
Nodes (20): _calls(), prefill_layers(), check(), _io(), main(), _pct(), _Pinned, _pool() (+12 more)

### Community 256 - "regtimer_check.py"
Cohesion: 0.10
Nodes (19): contextlib, litedram_core_refresher, random, __init__(), IdleRefresher, Module, A refresher that refreshes in the controller's idle time (docs/litedram.md…, check() (+11 more)

### Community 257 - "cache"
Cohesion: 0.50
Nodes (4): cache(), fixture, A fresh cache for every matrix size; the counts from zero., tiny()

### Community 258 - "test_acquire_rereads_hosts_file_while_waiting"
Cohesion: 0.50
Nodes (3): A wait that started with every host capped at 0 takes the raised cap (and the…, test_acquire_rereads_hosts_file_while_waiting(), count()

### Community 259 - "Timing: the wire, and what flip-flops buy"
Cohesion: 0.09
Nodes (21): 1. Where the delay is, 2. The tools alone (no RTL change), 3. Flip-flops in the RTL: copies per consumer, 4. The ASIC flow, 5. What flip-flops do not fix, 6. Fanout: what the nets reach, and what was cut, 7. The MXU and TMEM: the grant off the epilogue (TQ), 8. A real 150 MHz, and the card's DRAM (+13 more)

### Community 262 - "prompt_ids"
Cohesion: 0.50
Nodes (4): _chat(), prompt_ids(), `text` as a user turn of the model's chat template, with today's date pinned…, The prompt's token ids: PROMPT's, or (long) those of the most words of…

### Community 265 - "otpu-selftest"
Cohesion: 0.67
Nodes (3): Board simulation model, ISA simulator, otpu-selftest

### Community 266 - "selfcal.py"
Cohesion: 0.12
Nodes (24): decode(), held(), hold(), load(), mailbox(), mem_words(), The LiteDRAM core's own calibration CPU (tools/litedram/calcpu.py,…, selfcal_state decoded: {"done": bool, "channels": {ch: (state, error text)}}. (+16 more)

### Community 267 - "Expert"
Cohesion: 0.11
Nodes (14): Expert, One program's run on any backend: with its run args (the ISA simulator's run)…, ({name: (programs, run_args)}, the runs in order): a K/V and a layer run for…, The prefix's rows through every layer on `backend` (one slice), the K/V caches…, The action expert's denoising on the card (`Reference.denoise_step`): the…, The phases' `v`: the chunk's rows, the flow's x and actions, the time row, the…, The wrapper's projections (the suffix's and the readout's)., VLM layer li's expert weights and cache (an expert layer serves each of its… (+6 more)

### Community 269 - "BendMachine"
Cohesion: 0.08
Nodes (19): BendBackend, BendError, BendMachine, build(), _depth(), memoryview, ndarray, Path (+11 more)

### Community 273 - "test_smolvla.py"
Cohesion: 0.08
Nodes (19): pixel_shuffle(), transformers' SmolVLMConnector.pixel_shuffle: the patch rows' (h, w, d) block…, fixture, SmolVLA's numpy reference: its exact pieces and what lerobot's weights do to…, The flow's own schedule: dt = -1/num_steps, the step k at 1.0 + k * dt, the…, A padded language token's embedding is nobody's output: going it far away does…, The checkpoint's [hidden, ch, patch, patch] conv read as one matmul: the…, The embeddings add the position table at the bucketized fractional coordinates:… (+11 more)

### Community 274 - "PrefixCache"
Cohesion: 0.14
Nodes (10): Entry, PrefixCache, A saved context: tokens [0, n), its whole pages' keys, its tail's key (the last…, Contexts saved in a BlobStore for one model's layout (kvio.Layout), by their…, Page i's key: the tokens [0, (i + 1) P) (MTP: [0, (i + 1) P], `tokens` with the…, The device's context (its first len(tokens) positions hold `tokens`) into the…, Write the pages (and state) of match.entry for its first match.k tokens into…, The residual row an MTP entry keeps (Entry.held), or None. (+2 more)

### Community 277 - "test_stream.py"
Cohesion: 0.09
Nodes (42): f(), _family(), _family_case(), _family_f64(), parametrize, _rand_desc(), STREAM (docs/stream.md): the stream engine's instruction at the ISA level.…, The board's subset (docs/stream.md, 4.4): the state step's four scalar… (+34 more)

### Community 283 - "Eastern Roman Empire"
Cohesion: 0.67
Nodes (3): Byzantine Empire, Fall of Constantinople, Eastern Roman Empire

### Community 286 - "_Done"
Cohesion: 0.67
Nodes (3): _Done, Exception, A slot's gates finished early with an outcome already set (fmax objective).

### Community 287 - "Running-sum GATHER addressing"
Cohesion: 0.67
Nodes (3): Running-sum GATHER addressing, GATHER strength reduction champion, Strength reduce quantization addresses

### Community 288 - "Scoreboard range and slot reduction"
Cohesion: 0.67
Nodes (3): Oldest ready selection, Registered instruction fetch, Scoreboard range and slot reduction

### Community 290 - "DSP48E1"
Cohesion: 0.18
Nodes (8): DSP48E1, otpu_mx_col2, otpu_mx_colend, otpu_mx_front, otpu_ram_sdp, otpu_skew, otpu_mxce, otpu_pe

### Community 291 - "BlobStore"
Cohesion: 0.14
Nodes (7): BlobStore, ndarray, Path, Remove a blob from every tier (no on_drop call)., Wait until the blobs being spilled are on disk., durable: on disk too as soon as the writer gets to it (kept in RAM)., Every blob onto disk (a server's shutdown: a later one finds them), as the…

### Community 293 - "_fit_imem"
Cohesion: 0.40
Nodes (4): _fit_imem(), The board's loader takes at most IMEM's instructions (IMEM_WORDS / 8): a longer…, Start new programs on the same machine: DRAM, TMEM and ACT RAM are kept (as on…, _regs()

### Community 295 - "test_quant.py"
Cohesion: 0.12
Nodes (22): _e2m1(), _gather_run(), _mx_formats(), parametrize, Weight formats (opentpu/quant.py): the MX MXU's packers and scale rows, its MM…, quantize_mxu quantizes a tall matrix QUANT_ROWS rows at a time (a big…, A matrix stored in column parts (W_down's chunks) keeps its rows' quantization:…, kernels.gather's one-hot MMs on the ISA simulator: a table row (its element row… (+14 more)

### Community 299 - "Dataflow: where the bytes go, and folding the VPU into the MXU"
Cohesion: 0.08
Nodes (23): 1. Method: the ledger, 2.1 DRAM per decode token, by context (MB; simulated), 2.2 Per user, batched decode (MB per user; simulated), 2.3 Prefill, per row (MB; simulated; compile_rows, 4 rows at 544), 2.4 MoE decode, per layer (MB; simulated; prefix differences, every expert resident), 2.5 On chip (KB per token / row / user; simulated), 2. The ledger (task 1), 3. The fusion map (task 2) (+15 more)

### Community 300 - "TMEM study: fewer copies, pumped copies, more words"
Cohesion: 0.08
Nodes (23): 1. The banked TMEM on the FPGA, 2. A pumped TMEM, 3. More words, 4. Per board, As the ASIC has it: does not close, Bit-exact, Cycles, Kintex-7: out of context (+15 more)

### Community 301 - "vision"
Cohesion: 0.11
Nodes (22): check(), _cos(), _dkl(), greedy(), inputs(), load(), load_model_only(), logits() (+14 more)

### Community 302 - "Snapshots"
Cohesion: 0.11
Nodes (14): copy_programs(), merged(), The device area's end (bytes): the image arrays grow to it., Take a snapshot at `pos` (the context's state now) in place of the one at…, The latest snapshot at a position <= k (its j), or None., Write snapshot j back into the state regions of `slot`., Forget the snapshots taken after `pos` (the context changes from there)., The image holds state a rollback cannot rebuild from the KV cache… (+6 more)

### Community 303 - "make_handler"
Cohesion: 0.21
Nodes (21): make_handler(), _auth(), _body(), _chat(), _chat_delta(), _chat_stream(), _chunk(), _completion() (+13 more)

### Community 311 - "gates.py"
Cohesion: 0.13
Nodes (18): fnmatch, changed_paths(), directive_violations(), fp_internal_uses(), free_build_slots(), offlimits(), Evaluation gates for one candidate (a slot worktree). Each gate raises…, Paths not matching the component's allowed globs (or the agent notes). (+10 more)

### Community 324 - "test_serve_store.py"
Cohesion: 0.14
Nodes (13): _arr(), _cache(), _Dev, _Layout, The server's KV store (opentpu/serve/store.py): BlobStore's tiers (RAM, spilled…, A device whose position p holds 2 bytes of the hash of tokens [0, p] (a KV…, test_blobstore_pins_and_no_disk(), test_blobstore_spills_reads_back_and_drops() (+5 more)

### Community 341 - "validate"
Cohesion: 0.15
Nodes (24): run(), cosim_layers(), fit_model(), formats_of(), layers(), model(), moe_decode(), moe_fit() (+16 more)

### Community 342 - "flow.py"
Cohesion: 0.22
Nodes (20): shlex, clock_ns(), config(), config_mk(), main(), out_dir(), params(), prep() (+12 more)

### Community 343 - "Macro"
Cohesion: 0.11
Nodes (15): _constraints(), lef(), liberty(), Macro, main(), parse(), _power(), Path (+7 more)

### Community 344 - "cosim_cmd"
Cohesion: 0.12
Nodes (18): card_env(), case(), poke(), compile_any(), cosim(), cosim_cmd(), ledger(), LedgerMachine (+10 more)

### Community 345 - "WX"
Cohesion: 0.11
Nodes (18): _expand(), _fp4x(), _int8x(), _mxfp4(), _nvfp4r(), _qrows(), A weight as the device holds it: values deq [N, K] and, for MX formats, the…, Offsets per g elements -> per 16 (repeated). (+10 more)

### Community 346 - "_Phases"
Cohesion: 0.11
Nodes (10): started(), waited(), _FirstPick, _Phases, waited(), timed(), --trace: each turn's host phases from its start (before Chat.ask) to its first…, obj.attr stamped `name` (call: a prefill_layers call, whose runs are its own;… (+2 more)

### Community 347 - "layer_cycles"
Cohesion: 0.12
Nodes (21): att_tokens(), bytes_per_token(), dn_vop_cycles(), dstep_cycles(), group_format(), head_cycles(), kv_token_bytes(), layer_cycles() (+13 more)

### Community 348 - "The BCU1525 (Virtex UltraScale+ VU9P, 4 x DDR4, PCIe Gen3 x16)"
Cohesion: 0.11
Nodes (19): 10. SLR floorplan (unverified), 12. Day one: license to first tokens, 1. The board, 2. The accelerator on this board, 3. Pins (`boards/bcu1525/constraints/`), 5. PCIe and the block design (`boards/bcu1525/vivado/bd.tcl`), 6. Flow, 7. Resource estimate (yosys, UltraScale+) (+11 more)

### Community 349 - "IsaBackend"
Cohesion: 0.11
Nodes (11): _Capture, mk(), Engine backend: ISA simulator for every token but the last, which runs on the…, IsaBackend, The bit-exact ISA simulator, one persistent machine (DRAM keeps the KV cache).…, The Engine compiles the next run (a prefill chunk, or position p + 1) while the…, test_pipelining_gives_identical_tokens(), run() (+3 more)

### Community 350 - "vision_reference"
Cohesion: 0.14
Nodes (17): _attention(), _frame_end(), _gelu_tanh(), _grid_positions(), _groups(), _layer(), _lin(), _ln() (+9 more)

### Community 351 - "Image"
Cohesion: 0.11
Nodes (9): Image, qwen35's image with MiniCPM-V's vision side (`vision`: a VisionImage, its…, Staged vision's pieces against the expert slots past k a layer…, Global expert g in its slot's bytes; past the experts (staged vision), piece g…, qwen35's DRAM image, then the vision side's weights: load_vision's tensors of…, (programs, run_args): vis_copy_run of n rows, the chunk's row ("row") and the…, The image's RoPE tables as the host built them (qwen3.rope_tables at slots 0 ..…, load_vision's tensors read from the checkpoint as they are asked for, none kept… (+1 more)

### Community 352 - "checkpoint"
Cohesion: 0.10
Nodes (19): tools/qual/chatkv.py, the card check, dry run on the ISA simulator with a Gemma…, test_chatkv_tool_on_gemma4(), checkpoint(), _model(), fixture, Path, The tiny model (_model) saved by Hugging Face in d, with a word-level tokenizer…, otpu-chat --backend isa (the default) on a Gemma 4 checkpoint (checkpoint()):… (+11 more)

### Community 353 - "emulate"
Cohesion: 0.14
Nodes (20): check(), dequant(), emulate(), _expert(), family(), _final(), lg_of(), _moe_ffn() (+12 more)

### Community 354 - "macro_pin_side.py"
Cohesion: 0.16
Nodes (17): draw_overlay(), _label(), _load_block(), _load_font(), main(), _order_lefs(), parse_iopins(), parse_sides() (+9 more)

### Community 355 - "MiniCPM-V 4.7 (35B-A3B) on openTPU"
Cohesion: 0.11
Nodes (15): 1. The checkpoint, 3.1 The processor (host), 3.2 The vision tower (`MiniCPMV4_7VisionModel`, per crop: attention never crosses crops), 3.3 Canvas M-RoPE (`get_rope_index`, `mrope_mode: "canvas"`), 3. The vision side, 5.1 Text, 5.2 Vision, 5.3 The vision side's residence (+7 more)

### Community 356 - "The sequencer and the VPU: where the area goes, and what can give it back"
Cohesion: 0.11
Nodes (18): 1. Method, 2.1 The sequencer, 2.2 The VPU, 2. Where the area is (measured, OOC), 3. What the hazard check does on real programs (simulated), 4.1 (b) A cheaper check: coarser footprints, a smaller window, 4.2 (a) Explicit dependencies: what in-order units cost, 4.3 (a) Wait counts: three designs (+10 more)

### Community 357 - "TMEM without copies"
Cohesion: 0.11
Nodes (18): 10. Decisions for the coordinator, 1. Why the TMEM has copies, 3.1 Who produces what each port reads, 3.2 One copy without feedback, 3. Where the conflicts come from, 4. The design space, 5.1 The ordering a replay needs, 5.2 Tests (+10 more)

### Community 358 - "warm_report"
Cohesion: 0.14
Nodes (16): A PoolFile.warm thread's record: its start and end (time.time(); end None while…, warm_report(), log_warm(), watch(), The expert pool's read into the page cache (a PoolFile.warm thread) on `out`…, _HeldReads, _pool_server(), PoolFile's reads held until released (a slow disk); the read of expert `fail`… (+8 more)

### Community 359 - "RowTiles"
Cohesion: 0.11
Nodes (14): The masked block of query rows packed from several tokens at compile-time…, RowMasks at run-time positions (a tiled prompt run): `tiles` [(r0, r1, add)],…, Blocks of a packed query tile (tiled prefill): `full` whole blocks every row…, RowMasks, RowTiles, TileSeq, (blocks [(t0, n)], masks {t0: mask}) of a packed tile's span (pack_seq's: a…, The blocks a packed query tile attends over: rows r0 .. r0 + n - 1 of a tile at… (+6 more)

### Community 360 - "main"
Cohesion: 0.15
Nodes (19): class_rows(), main(), port_b_causes(), Path, Write profile dicts (to_data / isa_data / board_data) to a .otpuprof file., Totals of DRAM port-B streaming vs idle causes, or None without P/Q buckets., Per-opcode busy / wait / DRAM, busiest first (same columns as the app's class…, Structured overview of one profile (the terminal `summary` command, and --json). (+11 more)

### Community 361 - "wait_counts"
Cohesion: 0.14
Nodes (19): _mem(), Record which memory model the RTL ran against., arg_ranges(), _compute(), entries(), entries_key(), entries_many(), ndarray (+11 more)

### Community 362 - "_tiny"
Cohesion: 0.11
Nodes (13): _moe_mtp_weights(), fixture, Random mtp.* tensors for the tiny MoE (zero-centred norms; the MoE as the 35B's…, otpu-chat --mtp on a streamed MoE (streamed.engine(mtp=True)): the checkpoint's…, tools/qual/chatmoe.py --trace's host phases (_Phases) on a tiny MoE of 16…, (weights, spec): the tiny MoE with an LM head of its own (its int8 embedding…, test_chatmoe_traces_each_turns_host_phases(), apply_chat_template() (+5 more)

### Community 363 - "test_pure"
Cohesion: 0.14
Nodes (18): 2. Why Bend, needs_bend, check(), fp32_reference(), ndarray, parametrize, skipif, opentpu/fp32.py's result words for bend/test/fpvec.bend's op codes. (+10 more)

### Community 364 - "mtp_transplant.py"
Cohesion: 0.22
Nodes (15): accept(), gen(), handles(), is_minicpmv(), load_base(), main(), _mod(), MTP (+7 more)

### Community 365 - "srv.c"
Cohesion: 0.25
Nodes (15): Env, IoWork, Term, srv_arg_run(), srv_flush_run(), srv_full(), srv_hdr_run(), srv_io_run() (+7 more)

### Community 366 - "lens.py"
Cohesion: 0.17
Nodes (16): datetime, http_server, linecache, _bar(), _fmt_board(), _fmt_n(), openTPU Lens: record profiles of openTPU runs into files and explore them in a…, Per-bucket union of in-flight intervals, matching lens_app.html `build`. (+8 more)

### Community 367 - "prepare"
Cohesion: 0.12
Nodes (15): 4.4 Host, An image (a path, a data: URL, base64 or PIL) for the next message: a model…, decode(), ImageInput, keyed(), patches(), prepare(), An image as HF's processor reads it: a path, a data: URL or base64 string, or… (+7 more)

### Community 368 - "The workload scoreboard"
Cohesion: 0.12
Nodes (16): 2. The model, 3. Validation, 4. Baselines, 5. What-ifs, 6. What the numbers say, 7. Caveats and decisions for the user, 8. Calibration data and the co-sim campaign, BCU1525 DDR4-1600, 100 MHz (+8 more)

### Community 369 - "tmem_trace.py"
Cohesion: 0.22
Nodes (15): 2. Method, flow(), instructions(), lanes(), main(), ndarray, Per candidate (name, nsb, sbp, hash, rps, free ports): cycles with a RAM over…, EXPERIMENTAL (docs/tmem_nocopy.md): what the units read from TMEM, cycle by… (+7 more)

### Community 370 - "ndarray"
Cohesion: 0.13
Nodes (13): card_order(), mrope_rows(), position_ids(), ndarray, The RoPE rows of positions pos [3, n] (t, h, w; rope_index's) from the image's…, The NaViT position ids of an h x w patch grid in the side x side table…, [h w / k^2, k^2]: each k x k window's row indices of the h x w grid (row-…, [h w]: the raster indices of an h x w crop's patches in the card's window order… (+5 more)

### Community 371 - "quantize_mx"
Cohesion: 0.16
Nodes (17): import_mxfp4(), import_nvfp4(), NotExact, pack4(), pack_scales(), _pow2_f32(), ValueError, quantize_mx() (+9 more)

### Community 372 - "tile_model.py"
Cohesion: 0.21
Nodes (15): cmd_knee(), cmd_layers(), cmd_moe(), floor(), knee(), layer_chunks(), main(), mxu_cycles() (+7 more)

### Community 373 - "stream_program"
Cohesion: 0.13
Nodes (14): needs_server, both(), Every VOP function on random words with the special ones mixed in (the fp32…, A random STREAM (docs/stream.md), now and then a malformed one: bad ops,…, Random STREAMs: the same end state, or the same error (the fuzzer that found…, The parallel MXU (bend/simpar.bend: rows and outputs split over the cores) and…, The host's turn as isasim's: called once each time every slice that can run…, Run m on isasim and on the Bend machine from the same state: 'same', or 'error'… (+6 more)

### Community 374 - "BendSlice"
Cohesion: 0.14
Nodes (7): BendSlice, _Bytes, A slice's DRAM bytes as isasim's Slice.dram reads them (d[a:b], d[a]), from the…, Its DRAM's 32-bit words (isasim's Slice.m32[i])., One slice of a BendMachine as isasim's Slice shows itself to a WAITW host or a…, isasim's Slice.holds: whether WAITW ins's condition holds on its DRAM word now., _Words

### Community 375 - "_State"
Cohesion: 0.16
Nodes (10): args(), _hull(), _join(), _Pass, Registers (intervals) and, per unit, its last DEPTH[u] instructions' footprints…, Registers an instruction in [lo, hi) may write., The values as one interval within [0, 2^32) (a wrapped one: all of it)., _span() (+2 more)

### Community 376 - "test_a_streamed_chat_rolls_back_to_the_reply"
Cohesion: 0.14
Nodes (13): _greedy(), Plain greedy decode of n tokens from the logits `lg` of a prefill (an EOS ends…, streamed.engine's prompt (docs/offload.md 13.15): expert-major wherever it runs…, A greedy chat.sampler (with the model's soft cap) whose picks from logits (each…, otpu-chat's turns keep the context on a streamed MoE too (snapshots=1 through…, _recording(), test_a_streamed_chat_rolls_back_to_the_reply(), make() (+5 more)

### Community 377 - "_image"
Cohesion: 0.12
Nodes (16): argmax_ties(), composites(), _corner_words(), _image(), mm_negzero(), mul_add(), ndarray, quantizer() (+8 more)

### Community 378 - "run.sh"
Cohesion: 0.29
Nodes (14): baseline(), dataflow(), floorplan(), macro(), need(), OL_MACROS, OL_WORK, pin_side() (+6 more)

### Community 379 - "vpu_pump_lane.sv"
Cohesion: 0.19
Nodes (10): BUFG, MMCME2_ADV, otpu_mx_clk, otpu_mx_clk, otpu_fp, vp_fmma_deep, vp_fmma_split, vp_pair_base (+2 more)

### Community 380 - "Sampler"
Cohesion: 0.15
Nodes (11): _fill(), _loop(), _pick(), The R[kreg] largest of vals (a 1-D tile; knocked out to -inf as they are taken)…, The LM head's sink of the sampled loop (chat.sampler's pick on the device):…, The penalty's context gets tok: pa[tok] = 1 / R, pb[tok] = R., A new [1] tile holding T[base + stride * k] (k a tile holding a small integer)., Sampler (+3 more)

### Community 381 - "Cand"
Cohesion: 0.15
Nodes (10): Cand, cand1(), cand2(), cand3(), Two corner blocks: TMEM as 2 columns x 3 rows in each top corner (pins into a…, Three corners: one TMEM copy (2 x 2, pins into a 60 um channel) in the top…, lower-left corner (x, y) of the placed macro; orient R0 (pins left) or MY (pins…, stack keys downwards from y_top, left- or right-aligned (+2 more)

### Community 382 - "The simulators in Bend"
Cohesion: 0.14
Nodes (12): 1. Summary, 4. Laws, 5. Differential checks, 6. Speed, 7. Running it, 8. Limits and next steps, The simulators in Bend, WAITW's condition on the word it read. (+4 more)

### Community 383 - "reference.py"
Cohesion: 0.20
Nodes (13): 4.12 Slices at S > 1: which side of an MM to split, 1. The workloads, attention(), attention_layer(), gated_deltanet_step(), mlp(), float64 numpy references for the kernels (the math, not the hardware numerics)., q [Hq, d]; k, v [Hkv, T, d] -> [Hq, d]. (+5 more)

### Community 384 - "The card's infrastructure: what it provisions, what the work uses, and what cutting it buys"
Cohesion: 0.14
Nodes (13): 10.1 What already moves once, 10.3 The slice-to-slice path at S > 1: the cross-NUMA link, 10.5 The V^T append in time, and its layouts, 10.6 The opportunities, ranked by bytes, 10. Data movement: what moves more than once, and the link between slices, 11. Tools, 1. Inventory: the production build (91a9c2d3), 2. The memory path: the depths decode uses (+5 more)

### Community 385 - "StreamDesc"
Cohesion: 0.15
Nodes (11): _fsafe(), gdn_desc(), _payload(), A 24-bit payload as a float-safe word: exponent field 0x80 (a normal fp32 in…, A STREAM descriptor (docs/stream.md, section 3.2). Per row r of the stream S…, A linear-recurrence step (docs/stream.md, 5.2): slots q (0), b = k (1), a (2),…, Gated DeltaNet, exactly DSTEP (ks = DSTEP's gs): slots q (0), k (1); X = v; K0…, The v1 hardware's configuration for a descriptor (docs/stream.md, 4.3 / 4.4),… (+3 more)

### Community 386 - "Vision"
Cohesion: 0.19
Nodes (8): MiniCPM-V's images on an Engine whose image is a minicpmv.Image…, Each ImageInput's crops in order (thumbnail, slices) into vis rows from `row`:…, Staged weights (Spec.vision_staged): the pieces the programs read placed in…, A prompt's image side (ids: the whole sequence's token ids, its images in…, Each token's vis row (prefill_layers' vis): the image tokens' in order from…, The RoPE table's rows for a sequence (every token since slot 0, every crop's…, The table's own rows back at every slot (a text-only sequence: a chat's reset)., Vision

### Community 387 - "test_serve_takes_image_url_parts"
Cohesion: 0.14
Nodes (7): _png(), A character tokenizer with MiniCPM-V's markers as single ids (1000 + i), and a…, What Server takes of a scheduler.Worker; submit records the requests., otpu-serve's chat with image_url parts (api.Server on MiniCPM-V's spec): each…, test_serve_takes_image_url_parts(), _VTok, _Worker

### Community 388 - "_variant"
Cohesion: 0.18
Nodes (9): main(), The slot order `name` on server srv (this tree's ExpertServer: production's)., record(), asked(), begin_prefill(), end_prefill(), need(), replay() (+1 more)

### Community 389 - "3. Formats and accuracy"
Cohesion: 0.15
Nodes (11): 3.1 The accumulation itself, 3.2 Method, 3.3 Results (2000 tokens), 3.4 NVFP4 on LFM2.5: the position, 3.5 What the change means, 3.6 The card models: NVFP4 per kind, and MX against today, 3. Formats and accuracy, Activations as an MX quantizer leaves them: values (float64), and dg [...,… (+3 more)

### Community 390 - "otpu_quant"
Cohesion: 0.19
Nodes (11): dval, endfunction, endif, f32_t, function, otpu_tmem_breq, otpu_qdly, otpu_qscale (+3 more)

### Community 391 - "RunWords"
Cohesion: 0.15
Nodes (10): gemma4_prompt_run(), A prompt run of R rows (docs/prefill.md), gemma4_step's rows with their tokens…, lfm2_prompt_run(), A prompt run of R rows (docs/prefill.md), lfm2_rows with its tokens from out[]:…, qwen3_prompt_run(), A prompt run's position (docs/prefill.md): with a RunRows, the run-time…, A prompt run of R rows (docs/prefill.md), qwen3_rows with its tokens from…, RunWords (+2 more)

### Community 392 - "ndarray"
Cohesion: 0.17
Nodes (13): _e4m3_table(), gather_scales(), group_offsets(), _int8x(), ndarray, Relative squared reconstruction error ||W - deq||^2 / ||W||^2., int8: the hardware quantizer's rows (fp32.quantize_mx in groups of D, as QST…, What MM reads from scale rows [N, srs] (isasim's _mx_scales): Sw [N] fp32, and… (+5 more)

### Community 393 - "footprint"
Cohesion: 0.18
Nodes (13): _add(), _beats(), footprint(), _mk(), _norm(), _p(), otpu_pkg mk() over every value of the base: [lo, hi) clamped to the last byte;…, otpu_pkg fp_prod: the 24-bit a times the 32-bit w, low 32 bits. (+5 more)

### Community 394 - "Checker"
Cohesion: 0.17
Nodes (10): check_isasim(), Checker, counts(), An entry's seven counts (k_3 is 0: the VPU's is the mask)., An entry's VPU mask: bit r - 1, the r-th last VPU instruction., otpu_seq's +hz_sync file: lines 'pc k0 .. k6 n mask' (n unused)., Checks wait entries on a concrete execution: feed it each unit instruction as…, Run an isasim.Machine to its halt, checking every slice's wait words on the way… (+2 more)

### Community 395 - "conflict"
Cohesion: 0.21
Nodes (10): _coalesce(), conflict(), _fjoin(), Fp, _MemoPass, _ov(), What an instruction may touch: half-open [lo, hi) ranges per space, read and…, otpu_pkg conflict() (RAW, WAR, WAW); dram_only: conflict_dram(). (+2 more)

### Community 396 - "test_a_tiles_moe_prologue_takes_its_rows_at_once"
Cohesion: 0.18
Nodes (13): parametrize, A tile's MoE prologue (moe.moe_prologue_rows over the tile's T rows): the…, A tiny Qwen3.5-MoE in the 35B's shape on the card's configuration (MCOLS 4,…, The rows of the tiled runs an engine compiled., Qwen3.5-MoE in the 35B's shape (a DeltaNet pair shares its q and k), a prompt's…, With OTPU_TILE unset a Qwen3.5-MoE engine made with Engine's defaults (as…, OTPU_TILE=0 as a Qwen3.5-MoE engine is made: today's expert-major runs of…, test_a_tiles_moe_prologue_takes_its_rows_at_once() (+5 more)

### Community 397 - "test_loadcal.py"
Cohesion: 0.15
Nodes (5): opentpu.host.loadcal: the DDR3 read taps centred under the core's load. The…, A few iterations of the load (the m8 card's TMEM): the DMA's tiles are the…, Lane 0's calibrated eye narrows under load (taps 20-22) while the same data…, test_a_lane_takes_the_widest_eye_under_load_over_its_bitslips(), test_the_load_runs_on_the_isa_simulator()

### Community 398 - "otpu-serve: an OpenAI-style server on the card"
Cohesion: 0.18
Nodes (7): Measured on the card, otpu-serve: an OpenAI-style server on the card, Tests, The KV cache: pages, the store, the prefix cache, How far a rollback can go back with the sliding rings as they are: to position…, Take sequence 0's context back to at most its first k tokens (the tokens from k…, Sequence `seq`'s KV caches and state were written from outside (the server's KV…

### Community 399 - "The VPU: where it binds, and whether pumping or widening it pays"
Cohesion: 0.17
Nodes (11): 1. The VPU today, 3.1 The work (static inventory), 3.2 What the co-sim exposes, 3. Where the VPU binds, 4. The stream engine (Qwen3.5's DeltaNet), 5. Pumping: the experiment (`rtl/exp/vpu_pump/`), 6. Options, 7. Recommendation per board (+3 more)

### Community 400 - "bend_shadow.py"
Cohesion: 0.24
Nodes (10): hookimpl, A program's words: assembled words (compiler.Words) as they are, instructions…, words_of(), _log(), _ops(), pytest_configure(), pytest_runtest_setup(), pytest -p bend_shadow (with tests/ on the path): every isasim Machine.run also… (+2 more)

### Community 401 - "tb_mx"
Cohesion: 0.17
Nodes (6): lane_case, mx_top, otpu_fp, tb_mx, idle, send_row

### Community 402 - "Batch"
Cohesion: 0.26
Nodes (7): Batch, pool(), n spawned worker processes (they inherit no device or lock descriptor):…, An image build's matrices, quantized in `jobs` worker processes (default…, Take the looked-up matrices at the head of the queue: the finished ones, and…, Batch: every matrix's done() gets the quantizer's result, bit for bit, whether…, test_batch_quantizes_in_workers_through_the_cache()

### Community 403 - "test_model"
Cohesion: 0.20
Nodes (12): _cap(), _cos(), _model(), cfg with its DRAM cut to the model's image (power of two; at most the…, A tiny model on each architecture: a resident engine's prompt (runs of up to 8…, The device's embedding gathers (kernels/gather.py) with the one-hot operand…, Qwen3.5's resident decode at a 16K-word TMEM: its tiles placed next-fit leave…, _sized() (+4 more)

### Community 404 - "main"
Cohesion: 0.17
Nodes (12): devices(), walk(), drop(), extents(), held(), main(), pages_in(), ndarray (+4 more)

### Community 405 - "gen_pins.py"
Cohesion: 0.27
Nodes (10): board(), board_pins(), ddr4(), fetch(), main(), package(), The BCU1525's pin constraints (boards/bcu1525/constraints/*.xdc) from AMD's…, name -> (loc, attributes) (+2 more)

### Community 406 - "DSP48E2"
Cohesion: 0.24
Nodes (7): DSP48E2, otpu_mx_col2, otpu_mx_colend, otpu_mx_front, otpu_pack_pe, otpu_mxce, otpu_pe

### Community 407 - "4. Design sketch (task 3)"
Cohesion: 0.18
Nodes (11): 4.10 ACT RAM reads gated to the MM's columns (done), 4.11 The stationary operand, made stationary (next generation), 4.1 Rates: what the drain gives, what QUANT must take, 4.2 The drain's lanes: unchanged by the fold (one lane design at MCOLS 16), 4.3 QUANT's input path: the activation engine, 4.4 What remains of the VPU, 4.5 TMEM ports, single copy, 4.7 Slices and columns (+3 more)

### Community 408 - "MX MXU: accumulate in the column, scales as shifts, one epilogue per output"
Cohesion: 0.18
Nodes (11): 10. MCOLS 16 on the YPCB, out of context, 2. The MX column, 4. Attention on shared lanes, 5. Area and timing, 6.1 Co-sim, the YPCB's memory path, 6.2 An ideal port, 6.3 Scoreboard, 6.4 MoE expert FFNs (`tools/moe_prefill_cosim.py expert`: one expert's FFN on M rows, cycles) (+3 more)

### Community 409 - "test_lesim.py"
Cohesion: 0.20
Nodes (10): importlib_util, tools/offload/lesim.py (docs/offload.md 15): the decode timeline model and the…, [T, L, k] global ids, each layer's k distinct of its E., Every expert in a slot: a token is L requests of W0 each, then C0. One miss a…, The next layer's own misses sent after this layer's demand, gated to land…, A predictor whose 8 best are the layer's own top-8 (then 8 others): recall 1 of…, _req(), test_a_prediction_equal_to_the_routes_recalls_every_expert_and_miss() (+2 more)

### Community 410 - "_tdesc"
Cohesion: 0.31
Nodes (9): _stack(), expert_layer(), q(), stack(), text_layer(), SimpleNamespace, The phases' `v`: the prefix's rows, RoPE rows and mask tiles, the widths., The kernels' views: `q(name)` / `t(name)` (a placed matrix as QTensor.weight,… (+1 more)

### Community 411 - "gen_warm.py"
Cohesion: 0.25
Nodes (10): gen_what(), _main(), The decode loop's bucket programs compiled ahead of a chat's or server's first…, The program cache's `what` of a bucket's generate programs…, The samplers a chat's or server's decode loop compiles for: greedy (None) and,…, The background process compiling eng's generate programs (its multiprocessing…, A bucket's generate programs into the program cache's disk, and with waitc…, samplings() (+2 more)

### Community 412 - "crops"
Cohesion: 0.22
Nodes (11): best_resize(), crops(), ensure_divide(), get_sliced_grid: (rows, cols) of the slices, or None (the thumbnail alone)., get_refine_size: the size the image is resized to before it is cut into the…, torchvision's bicubic resize with antialiasing of a uint8 [3, H, W] tensor…, An image (uint8 [3, H, W]) as the processor cuts it: ([the thumbnail,…, find_best_resize: (h, w) of about scale^2 pixels at the aspect ratio when the… (+3 more)

### Community 413 - "fake_w"
Cohesion: 0.22
Nodes (8): fake_w(), MXW, quantize_mxu(), W [N, K] in an MXU weight format ("int8", "int4", "fp4" or "nvfp4"): the DRAM…, A weight as the MXU holds it: its values (float64 [N, K]) with the groups'…, (float32 values stay float32: a big matrix held at half the memory.), Its values in another float type, the offsets kept., W [N, K] as the MXU holds it in format fmt (quantize_mxu, dequantized;…

### Community 415 - "seq_vpu/report.py"
Cohesion: 0.31
Nodes (10): cycles(), hazards(), main(), _order(), parse_hz(), Path, EXPERIMENTAL (docs/seq_vpu.md): tables from run_cosim.sh's results. python3…, {(workload row, candidate): (cycles, flag)}; flag "" ok, "!" not bit-exact, "?"… (+2 more)

### Community 416 - "main"
Cohesion: 0.24
Nodes (11): kind(), label(), main(), parse(), parse_all(), parse_stages(), report_checks -format full: the worst paths, with their cells., report_checks -format summary: every endpoint's worst path (start, end, slack). (+3 more)

### Community 417 - "dequant_async"
Cohesion: 0.18
Nodes (9): dequant_async(), read(), submit(), _Pending, ndarray, A weight being quantized (dequant_async): get() -> WX., dequant, its row jobs queued on the worker processes (when there are, and a is…, Tensor n (expert e of a fused one) as fp32, not kept by W (qwen3.Weights keeps… (+1 more)

### Community 418 - "_g4_run"
Cohesion: 0.20
Nodes (11): _g4_run(), chunks(), _g4q(), _head(), _kv_mode(), emulate's results from the head's inputs hs {label: [T, hidden]} (the final…, _run's rows of emulate's results., tools/gemma4_quant_eval.py (emulate). (+3 more)

### Community 419 - "mcpv2.sh"
Cohesion: 0.25
Nodes (10): chat(), OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, PYTHONPATH, REFOF, RUN, mcpv2.sh script, summary() (+2 more)

### Community 420 - "mtps.sh"
Cohesion: 0.29
Nodes (9): live(), one(), OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, mtps.sh script, stop_tree(), tree(), warm() (+1 more)

### Community 421 - "The ASIC timing loop: RTL and physical design together"
Cohesion: 0.20
Nodes (8): Memories, openTPU as an ASIC, The block, 1. The loop, 2. The prompt, 3. openTPU `nangate45-small` at 3.0 ns, 4. Pitfalls met on the way, The ASIC timing loop: RTL and physical design together

### Community 422 - "4.3 Image rows into the prompt"
Cohesion: 0.24
Nodes (8): 4.1 Text path, 4.3 Image rows into the prompt, 4.5 The host / device split, 4. Mapping onto openTPU, load_vision(), MiniCPM-V 4.7: its language model qwen35's Spec (Qwen3.5-MoE), its vision side…, The vision tower's and projector's tensors (fp32 numpy), by their checkpoint…, Spec

### Community 423 - "a8x"
Cohesion: 0.22
Nodes (6): a8x(), ActQ, d = floor(log2(row amax / block amax)), the largest power-of-two step that…, int8 per row (fp32: amax/127) times 2^-d per g elements of the last axis., An MX activation quantizer as formats_scan's layers call it, fq(x, D): every MM…, _row_rel()

### Community 424 - "_main"
Cohesion: 0.22
Nodes (8): HTTPServer, main(), _main(), The HTTP server (not started: serve_forever(), or start it on a thread)., serve(), batches(), The engine runs batched steps., ThreadingHTTPServer

### Community 425 - "kv_report"
Cohesion: 0.20
Nodes (8): kv_options(), kv_parts(), kv_report(), load(), Ledger JSONs from paths or glob patterns, in a stable order., A run's KV bytes (K values and scales, V values, V's per-token scales by LD),…, {option: (KV read bytes, append bytes, K advances, V advances, q.K^T outputs an…, dataflow.py kv JSONs...: the KV options of the decode / batch runs.

### Community 426 - "_kv_parts"
Cohesion: 0.20
Nodes (10): _int6_rows(), _kv_parts(), _mxfp6_rows(), V rows [..., d] as E2M1 values (round to the nearest grid point, ties to the…, V rows [..., d] as int4 values (-7 .. 7) and one scale a row (max |v| / 7)., Rows [..., n] in int6 as int8x's quantizer with 31 levels: Sw = amax / 31 a…, Rows [..., n] in MXFP6 (OCP MX: E2M3 elements, an E8M0 scale a block of B along…, (Kw, Vp, Vw, window) of KV format kv (_KV) over K and V [T, n_kv, d]: Kw… (+2 more)

### Community 427 - "em_slotsim.py"
Cohesion: 0.29
Nodes (9): end_state(), main(), ndarray, Path, Decode slot hits after a prompt, by the slots' state at the prompt's end…, LRU: state holds the slots' experts, the most recent last; ids a row's experts., The slots after a prompt of `rows` ([P, k] expert ids) under `kind`., run() (+1 more)

### Community 428 - "hostr21.sh"
Cohesion: 0.33
Nodes (9): cs(), ecc(), live(), OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, hostr21.sh script, stop_tree(), tree() (+1 more)

### Community 429 - "mcpv3.sh"
Cohesion: 0.27
Nodes (9): chat(), OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, PYTHONPATH, REFOF, RUN, mcpv3.sh script, summary() (+1 more)

### Community 430 - "openTPU on NanGate45 (OpenROAD)"
Cohesion: 0.22
Nodes (8): openTPU on NanGate45 (OpenROAD), Outputs, Reference results, Run, Settings that matter (and why), Tools, What prep makes (build/asic/POINT/), Where to start

### Community 431 - "FakeBoard"
Cohesion: 0.28
Nodes (4): FakeBoard, load_config(), Two FakeCsr channels behind one CSR space: channel 1's names (ddrphy1_*, ...)…, The PHY settings and init sequence of a LiteDRAM build: its sdram_init.py…

### Community 432 - ".build"
Cohesion: 0.22
Nodes (4): put(), The table of the resident pieces' addresses (uint32, pieces() order)., The vectors (address, values): the checkpoint's tensors (load_vision's), each…, Write the vectors and (resident) the pieces and their table (W: load_vision's…

### Community 433 - "Tensor"
Cohesion: 0.22
Nodes (5): A checkpoint tensor as its card placement names it: its canonical name (the…, The MM's K width here: the padded one, or the tensor's own for the verbatim., The M side's elements: the leading axes' product (a vector is one row)., The placed bytes: the K-padded rows in the run's format., Tensor

### Community 434 - "quantize"
Cohesion: 0.25
Nodes (9): dequantize_mxu(), elements(), quantize(), Quantized, Quantize-dequantize W [N, K] in one of the formats of the module docstring., Bytes [..., n] -> nibble codes [..., 2n], the low nibble first., The integer elements w [N, K] the MXU multiplies (int8; 4-bit codes decoded)., The matrix [N, K] (float64) that MXU rows and their scale rows stand for: w m… (+1 more)

### Community 435 - "parametrize"
Cohesion: 0.25
Nodes (9): _layers_dram(), parametrize, The layer blocks (weights, KV cache, conv state) of every slice: all but the…, Prefill in chunks (the convolution over the chunk's rows and the ring, causal…, The MLP's F chunks as a hardware loop (lfm2.MLP_UNROLL_BODIES: LFM2-2.6B's…, The image with its matrices quantized in worker processes…, test_tiny_chunked_prefill_is_bit_exact(), test_tiny_image_built_in_workers() (+1 more)

### Community 436 - ".make"
Cohesion: 0.28
Nodes (6): _beats(), __init__(), mem_read(), mem_write(), reg_read(), reg_write()

### Community 437 - "test_restore_is_the_context"
Cohesion: 0.22
Nodes (9): _big(), _bits(), parametrize, Qwen3 (the KV caches hold the whole context): the pages of a 300-token context…, The configuration with room for a staging area past the image., Context A (300 tokens: a whole page and part of one), saved; the device then…, test_partial_restore_of_a_longer_context(), test_restore_is_the_context() (+1 more)

### Community 438 - "_DeviceCodes"
Cohesion: 0.25
Nodes (4): _DeviceCodes, The int8 rows of a device run (every fp32.quantize_mx call: the ISA simulator's…, (max |r - r_device|, the device's codes) of the group r [n] (a longer device…, q, the emulation's codes of the groups r [g, n], with the device's where r is…

### Community 439 - "emprol.sh"
Cohesion: 0.28
Nodes (7): ARGS, MD, OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, run(), emprol.sh script, warm()

### Community 440 - "command"
Cohesion: 0.25
Nodes (9): command(), exec_mode(), The slot tree's name on the build host (~/otpu-test/<name>)., The argv and environment that run `cmd` (argv[0] "python" = the test…, Drops Verilator builds older than a day from the shared cache on the build host…, Removes the slot's tree from the build host (EXEC=remote)., remote_clean(), remote_name() (+1 more)

### Community 441 - "GateFailure"
Cohesion: 0.28
Nodes (8): full_design(), GateFailure, Exception, pytest(), Area and fmax of the component's synthesis parts. backend yosys runs here;…, The whole board built on the build host at core_mhz (the fmax objective's last…, synthesize(), _tail()

### Community 442 - "nangate45-small with planned macro placement (OpenLayout)"
Cohesion: 0.25
Nodes (7): Candidates, Images, nangate45-small with planned macro placement (OpenLayout), Open, Results, Run, Steps

### Community 443 - "bcu1525/run_vivado.sh"
Cohesion: 0.29
Nodes (7): OTPU_FAST, OTPU_IP_CACHE, OTPU_SEQ_WC_GEN, PCIE_LANES, run(), run_vivado.sh script, TMEM_URAM

### Community 444 - "otpu_fpga_top_bcu"
Cohesion: 0.29
Nodes (4): IBUFDS, IOBUF, otpu_bcu_sys, otpu_fpga_top_bcu

### Community 445 - "3.7 The production finals"
Cohesion: 0.25
Nodes (6): 3.7 The production finals, The down projection's QACT ranges over the expert's own width F0, for an…, mx_matmul(), h @ w.T (float64) as MM sums it: w [N, K] the streamed matrix's values with its…, _counted_mm(), quant.mx_matmul, counting for the variant running (_AT) what the window drops,…

### Community 446 - "6. Measurements"
Cohesion: 0.25
Nodes (8): 6.1 The grant model and the first RTL, 6.2 What the LUTs are, 6.3 Out of context, 6.4 The one copy: the ASIC form, then the pumped FPGA form, 6.5 With WAITC, 6.6 Fewer consumers (no feedback), 6.7 With the MX column, 6. Measurements

### Community 447 - "card_fit.py"
Cohesion: 0.39
Nodes (7): glob, fit_w(), main(), post_c(), The card's side of serve_emu.py, from a card session's runs (moe_card --hint-…, Per request of the trace ("d" polls): its post, critical end, misses and the…, _requests()

### Community 448 - "BusBusy"
Cohesion: 0.25
Nodes (7): IOError, BusBusy, I2CError, Nack, The bus did not go idle (another master), or arbitration was lost on every…, A line stays low with every driver released (SCL held beyond the stretch…, StuckBus

### Community 449 - "alloc"
Cohesion: 0.25
Nodes (8): alloc(), build(), desc(), prog_bytes(), SimpleNamespace, A bucket program's slot in the chain area (bytes): two programs of IMEM's…, DRAM of the generate loop: the state block, out[] (one fp32 id per position),…, _vpad()

### Community 450 - "column_parts"
Cohesion: 0.25
Nodes (8): column_parts(), part_rows(), part_scales(), Bytes of one weight row's scale row (its stride srs) for K elements: Sw, then…, The scale rows of blocks k0 .. k0 + kb - 1 of rows with scale rows srows, as a…, Columns c0 .. c1 of MXU element rows as rows of their own (4-bit: c0 a multiple…, Quantized rows of K columns (quantize_mxu's) as column parts of C: [(element…, scale_bytes()

### Community 451 - "_Detok"
Cohesion: 0.25
Nodes (4): _Detok, _Locked, chat.Detok, the special tokens' text kept or skipped., A tokenizer whose decode holds a lock (the API's threads encode with it…

### Community 453 - "orfs_home"
Cohesion: 0.25
Nodes (8): orfs_home(), Path, The native OpenROAD-flow-scripts ORFS_HOME names (checked: its env.sh and the…, prep's yosys: YOSYS, else the native ORFS's own (slang built in), else yosys on…, yosys(), Path, paths.tcl through ORFS's `make run`: the native ORFS where ORFS_HOME names one…, run()

### Community 454 - "SelfCal"
Cohesion: 0.25
Nodes (6): add(), LiteXModule, The memory's initial content (before the Verilog is written)., The CPU in a CPU-less LiteX SoC (gen_core.py, ld_test.py): its CSRs pinned at…, firmware: the image as 32-bit words (selfcal_fw/fw.py words()), None for an…, SelfCal

### Community 455 - "emc1.sh"
Cohesion: 0.32
Nodes (7): ARGS, busy(), M, OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, emc1.sh script, warm()

### Community 456 - "pooldisk.sh"
Cohesion: 0.29
Nodes (7): mark(), MODEL, OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, POOL, PYTHONPATH, pooldisk.sh script

### Community 457 - "OpenROAD Init Script"
Cohesion: 0.29
Nodes (6): OpenROAD Init Script, Output style, Pitfalls, Required order, Things to skip / preserve based on intent, Wire-RC layers per PDK

### Community 458 - "host_load_run"
Cohesion: 0.43
Nodes (5): Env, IoWork, Term, host_load_run(), host_save_run()

### Community 459 - "15. Chunked DeltaNet (proposal, parked, 2026-10-14)"
Cohesion: 0.29
Nodes (7): 15.1 What it would gain, 15.2 The phase split, 15.3 Fits, 15.4 Numerics, 15.5 Plan, when taken up, 15.6 Other ways, 15. Chunked DeltaNet (proposal, parked, 2026-10-14)

### Community 460 - ".size"
Cohesion: 0.29
Nodes (4): zeros(), (width, height) in um: the height fits the pins (at least a square's), the…, (pin, direction, y of the pin's lower edge) from the bottom margin up., _snap()

### Community 461 - ".can_generate"
Cohesion: 0.29
Nodes (4): The bitstream runs the generate programs: RLD, VOP ARGMAX, HALT CHAIN (CAPS…, generate_card works here: resident decode on a backend that runs the generate…, engine(), ref()

### Community 462 - "gather_row"
Cohesion: 0.29
Nodes (7): gather_record(), gather_row(), _mms(), The one-hot MMs of a row viewed as blocks (int8: qv [nb, D]; 4-bit: chunks, qv…, Row `row` (an int or a run-time value) of a row-major table [N, K] (int8 or…, Row `row` of a table packed by pack_records (S blocks per record; tab.shape[1]…, k()

### Community 463 - "seq_vpu/run_cosim.sh"
Cohesion: 0.29
Nodes (5): OTPU_DSTEP, OTPU_PAIR, OTPU_STREAM, PYTHONPATH, run_cosim.sh script

### Community 464 - "vpu_pump/run_cosim.sh"
Cohesion: 0.29
Nodes (5): OTPU_DSTEP, OTPU_PAIR, OTPU_STREAM, PYTHONPATH, run_cosim.sh script

### Community 465 - "_orfs"
Cohesion: 0.29
Nodes (7): _orfs(), Path, A built ORFS as orfs_home checks it: env.sh, the installed openroad., ORFS_HOME (a built ORFS) runs make in it, on every core unless told; without it…, YOSYS, else the native ORFS's own yosys, else the one on PATH; none is an error., test_prep_yosys(), test_run_native_else_docker()

### Community 466 - "kv"
Cohesion: 0.29
Nodes (7): kv(), moe(), moe_g2(), fixture, No MoE: the attention, PLE and MLP-width parts alone., 8 experts 96 wide, top 2, beside the 320-wide MLP., moe with pre_feedforward_layernorm_2's gain heavy-tailed, as the 26B's (its max…

### Community 467 - "StubEngine"
Cohesion: 0.29
Nodes (3): Engine stand-in: one step per token, a prompt up to 4 tokens per run, a fixed…, StubEngine, __init__()

### Community 468 - "test_chat_loads_the_tokenizer_on_a_thread"
Cohesion: 0.29
Nodes (5): otpu-chat refuses a checkpoint without a chat template (a base model: it…, otpu-chat loads the tokenizer (importing transformers takes seconds) on a…, test_chat_loads_the_tokenizer_on_a_thread(), test_chat_refuses_a_checkpoint_without_a_template(), load()

### Community 469 - "main"
Cohesion: 0.29
Nodes (6): _fs(), head_name(), main(), chunks(), The checkpoint tensor of the LM head (the embedding where tied) and its file., states()

### Community 471 - "run_ms"
Cohesion: 0.33
Nodes (6): main(), passes(), ndarray, Expert-major's passes of up to c entries of one expert., A layer's expert run, ms: each pass max(stream, ceil(m / 2) c(2) / x), m its…, run_ms()

### Community 472 - "emdef3.sh"
Cohesion: 0.38
Nodes (6): busy(), M, OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, emdef3.sh script, warm()

### Community 473 - "emdef4.sh"
Cohesion: 0.38
Nodes (6): busy(), M, OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, emdef4.sh script, warm()

### Community 474 - "les1.sh"
Cohesion: 0.38
Nodes (6): busy(), M, OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, les1.sh script, warm()

### Community 475 - "mtp1.sh"
Cohesion: 0.38
Nodes (5): busy(), OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, mtp1.sh script, warm()

### Community 476 - "mtp2.sh"
Cohesion: 0.38
Nodes (5): busy(), OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, mtp2.sh script, warm()

### Community 477 - "pfB.sh"
Cohesion: 0.33
Nodes (6): ARM, OTPU_IMG_CACHE, OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, run(), pfB.sh script

### Community 478 - "acquire"
Cohesion: 0.38
Nodes (7): acquire(), _count(), free_slots(), max_jobs_on(), _override(), Vivado jobs the build hosts could start now (their caps less what runs there;…, Blocks until a host (in priority order) runs fewer than max_jobs Vivado jobs,…

### Community 479 - "Macro Placement Checker"
Cohesion: 0.33
Nodes (5): Gate A — Before detailed placement / CTS, Gate B — On timing miss, pick the refinement scale, Macro Placement Checker, Reporting, When to run

### Community 480 - "Post-Route Timing Check (OpenROAD)"
Cohesion: 0.33
Nodes (5): Commands, Post-Route Timing Check (OpenROAD), Reporting, Stop criteria, When to run

### Community 481 - "Skill: Whole-die-with-pins image snapshot"
Cohesion: 0.33
Nodes (5): Notes, Skill: Whole-die-with-pins image snapshot, Standalone tool: `save_die_image.py`, The code path (flow), What "whole die with pins" means

### Community 482 - "Skill: Macro pin-side highlight"
Cohesion: 0.33
Nodes (5): Options, Outputs (in `--out-dir`, prefixed `<design>_`), Skill: Macro pin-side highlight, Usage, What it does

### Community 483 - "openTPU — 나이별 설명 (ELI5 / ELI10 / ELI20 / ELI40)"
Cohesion: 0.33
Nodes (5): ELI10 (10살), ELI20 (20살), ELI40 (40살, 엔지니어), ELI5 (5살), openTPU — 나이별 설명 (ELI5 / ELI10 / ELI20 / ELI40)

### Community 484 - "em_pass_order"
Cohesion: 0.33
Nodes (6): em_mxu_cost(), em_pass_order(), em_short_rows(), An expert pass's MXU time on m rows, in cycles a chunk of its weights…, Every pass size m <= ACT_ROWS, the best first: the least time an entry,…, The most rows a pass of C entries computes for less MXU time than C's (0:…

### Community 485 - "build_jobs"
Cohesion: 0.33
Nodes (5): build_jobs(), mem_gb(), The worker processes an image build quantizes in: OTPU_BUILD_JOBS, else the…, MemAvailable in GiB (None where /proc/meminfo has none)., test_build_jobs_fit_in_memory()

### Community 486 - "_nv"
Cohesion: 0.40
Nodes (6): e4m3(), _nv(), nvfp4 with a per-row fp32 scale (docs/mx_mxu.md 3.2's w_nvfp4(a,…, Round |x| to the nearest value of an ascending non-negative grid (ties to the…, Round non-negative values to E4M3 (RNE, saturating at 448)., round_to_grid()

### Community 487 - "fake_act"
Cohesion: 0.33
Nodes (5): fake_act(), x [..., K] quantized as QACT / QST quantize it (docs/isa.md "Quantization"), in…, The emulation's int8 points (quant.fake_act, through which every activation, K…, _teacher_forced(), fa()

### Community 488 - "MXAct"
Cohesion: 0.40
Nodes (3): MXAct, Activations as QACT leaves them (float64 values) with `da`, each group of D/8…, Rows sl (an index or slice of the leading axes) with their offsets.

### Community 490 - "tmem_nocopy/run_cosim.sh"
Cohesion: 0.33
Nodes (5): OTPU_DSTEP, OTPU_PAIR, OTPU_STREAM, PYTHONPATH, run_cosim.sh script

### Community 491 - "_hf_tiny"
Cohesion: 0.33
Nodes (6): _hf_tiny(), fixture, A tiny random MiniCPM-V 4.7 of HF's own classes (transformers >= 5.18), fp32., A tiny Qwen3.5-MoE (untied, V-token vocabulary) saved as MiniCPM-V's checkpoint…, _text_config(), tiny()

### Community 492 - "traced"
Cohesion: 0.40
Nodes (4): One decode step (slot 0) and one greedy step per row count with the trace…, traced(), instrs(), one()

### Community 493 - "emdef2.sh"
Cohesion: 0.40
Nodes (5): M, OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, emdef2.sh script, warm()

### Community 494 - "emdefault.sh"
Cohesion: 0.40
Nodes (5): M, OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, emdefault.sh script, warm()

### Community 495 - "mtpt.sh"
Cohesion: 0.40
Nodes (4): OTPU_IMG_CACHE_FREE_GB, OTPU_IMG_CACHE_GB, mtpt.sh script, warm()

### Community 496 - "Q: Alveo U50에서 custom HW와 LLM 가속 연구를 할 때 openTPU와 Terafly 중 어느 기반이 적합한가?"
Cohesion: 0.40
Nodes (4): Answer, Outcome, Q: Alveo U50에서 custom HW와 LLM 가속 연구를 할 때 openTPU와 Terafly 중 어느 기반이 적합한가?, Source Nodes

### Community 499 - ".serve"
Cohesion: 0.40
Nodes (4): _bucket_causes(), g(), take(), The host's expert server on the backend's DRAM (moe.serve).

### Community 500 - "serve"
Cohesion: 0.40
Nodes (3): Serve the app and the profile file at http://127.0.0.1:<port>/ (the app fetches…, serve(), test_server_serves_app_and_profile()

### Community 503 - "test_moe_fold.py"
Cohesion: 0.50
Nodes (4): _gelu_tanh(), opentpu/llm/moe.py's Gemma 4 folds (docs/offload.md section 11.2): the router's…, Gemma 4's MoE block from the folded weights (moe.gemma_router,…, test_gemma_folds_match_hf()

### Community 505 - "timed"
Cohesion: 0.40
Nodes (5): cpu(), ndarray, CPU seconds of this process plus the XDMA driver's kernel threads…, Per-call wall times (s) and the CPU seconds (cpu()) of reps calls., timed()

### Community 506 - "scoreboard_campaign.sh"
Cohesion: 0.50
Nodes (4): OTPU_SIM_TMP, PYTHONPATH, run(), scoreboard_campaign.sh script

### Community 507 - "SKILL_planner.md"
Cohesion: 0.50
Nodes (3): Orientation codes, Place a macro, Planning rules

### Community 508 - "Q: 현재 모델 구조의 TPU 구조는 어떻게 디자인되어있어?"
Cohesion: 0.50
Nodes (3): Answer, Q: 현재 모델 구조의 TPU 구조는 어떻게 디자인되어있어?, Source Nodes

### Community 509 - "Q: TPU의 구조 중 MXU는 systolic array야?"
Cohesion: 0.50
Nodes (3): Answer, Q: TPU의 구조 중 MXU는 systolic array야?, Source Nodes

### Community 510 - "Q: 현재 해당 코드는 xilinx에 제공하는 api를 많이 쓴 형태야? 즉 다시 말해서 해당 systemverilog 구조를 들고가서 설계하면 설계하기가 어려운 구조야?"
Cohesion: 0.50
Nodes (3): Answer, Q: 현재 해당 코드는 xilinx에 제공하는 api를 많이 쓴 형태야? 즉 다시 말해서 해당 systemverilog 구조를 들고가서 설계하면 설계하기가 어려운 구조야?, Source Nodes

### Community 511 - "Q: xilinx의 IP로 되어있다면 해당 IP를 걷어내고 verilog로 최적화를 한다거나 synopsis design complier로 디자인한다던가 하는 방법이 가능해? 내가 전체적으로 원하는 것은 가속기 unit 만 custom HW로 만드는 구조를 원해"
Cohesion: 0.50
Nodes (3): Answer, Q: xilinx의 IP로 되어있다면 해당 IP를 걷어내고 verilog로 최적화를 한다거나 synopsis design complier로 디자인한다던가 하는 방법이 가능해? 내가 전체적으로 원하는 것은 가속기 unit 만 custom HW로 만드는 구조를 원해, Source Nodes

### Community 512 - "Q: xilinx 사의 DSP48E1 이 어떤 역할을 해주는 구조야?"
Cohesion: 0.50
Nodes (3): Answer, Q: xilinx 사의 DSP48E1 이 어떤 역할을 해주는 구조야?, Source Nodes

### Community 513 - "Q: 현재 MXU 구조를 이해할 수 있도록 그림을 그려줄 수 있어?"
Cohesion: 0.50
Nodes (3): Answer, Q: 현재 MXU 구조를 이해할 수 있도록 그림을 그려줄 수 있어?, Source Nodes

### Community 514 - "Q: 그러면 현재 128x128 systolic array 라는거야?"
Cohesion: 0.50
Nodes (3): Answer, Q: 그러면 현재 128x128 systolic array 라는거야?, Source Nodes

### Community 515 - "Q: systolic array를 위와 같이 만든 이유가 무엇이라고 설명하고 있어?"
Cohesion: 0.50
Nodes (3): Answer, Q: systolic array를 위와 같이 만든 이유가 무엇이라고 설명하고 있어?, Source Nodes

### Community 516 - "prebuild"
Cohesion: 0.50
Nodes (4): prebuild(), Build (and drop) the image an Engine with this configuration and these formats…, On a configuration whose sequencer takes wait entries (SEQ_WC, EXPERIMENTAL:…, waits_ahead()

### Community 517 - "server"
Cohesion: 0.50
Nodes (4): counters(), The expert server's counts so far (None without one): the requests' hits and…, fixture, server()

### Community 518 - "li"
Cohesion: 0.83
Nodes (4): li(), pw(), wq(), _g4_kind()

### Community 519 - "mx_mxu/run_ooc.sh"
Cohesion: 0.67
Nodes (3): PATH, run_ooc.sh script, viv()

### Community 520 - "seq_vpu/run_ooc.sh"
Cohesion: 0.67
Nodes (3): PATH, run_ooc.sh script, viv()

### Community 522 - "vpu_pump/run_ooc.sh"
Cohesion: 0.67
Nodes (3): PATH, run_ooc.sh script, viv()

### Community 524 - "generic/otpu_tech_ram.sv"
Cohesion: 0.50
Nodes (3): otpu_ram_1r1w_be, otpu_ram_1r1w_ra, otpu_ram_1rw1r

### Community 525 - "gmoe"
Cohesion: 0.50
Nodes (4): gmoe(), fixture, test_gemma4_moe's tiny Gemma 4 MoE: 8 experts 96 wide, top 2, beside the…, tiny()

### Community 526 - "mcpv1.sh"
Cohesion: 0.50
Nodes (3): PYTHONPATH, RUN, mcpv1.sh script

### Community 527 - "greedy"
Cohesion: 0.50
Nodes (4): digest(), greedy(), A logits vector's fp32 bits' sha256 (16 hex digits) and its top 5 [(id, value)]., n greedy tokens after the prompt, past EOS (no stop ids), and the digests of…

### Community 528 - "_fit_rows"
Cohesion: 0.50
Nodes (4): _fit_rows(), The compiler's prefill rows (tools/scoreboard_cosim.py probe):…, (TMEM rows, IMEM rows) of a prefill run in a bucket: the probe's, interpolated…, rmax_table()

### Community 530 - "vivado_cmd"
Cohesion: 0.50
Nodes (4): docker_cmd(), The command line for one Vivado batch script: a docker run (as `make bit` runs…, The docker run line for one Vivado batch script (as `make bit` runs Vivado)., vivado_cmd()

## Knowledge Gaps
- **502 isolated node(s):** `OL_WORK`, `OL_MACROS`, `PLATFORM_DIR`, `OTPU_IP_CACHE`, `OTPU_FAST` (+497 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 5451 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **120 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Engine` connect `Engine` to `qwen3.py`, `pathlib`, `SimTransport`, `prebuild`, `test_host.py`, `test_qwen35_moe.py`, `mx_formats.py`, `server`, `_cfg`, `card`, `test_a_tiles_moe_prologue_takes_its_rows_at_once`, `.__init__`, `MTPDecoder`, `Spec`, `otpu-serve: an OpenAI-style server on the card`, `test_qwen35.py`, `streamed.py`, `test_model`, `load_spec`, `model_dir`, `test_gemma4_moe.py`, `chat.py`, `mtp_decode.py`, `Chat`, `prefill.py`, `test_lfm2_moe.py`, `Config`, `board_config`, `IsaCard`, `parametrize`, `test_restore_is_the_context`, `current`, `test_validate.py`, `_model`, `CompileError`, `test_tiled.py`, `Spec`, `.can_generate`, `_fake_w`, `test_serve_api.py`, `The BCU1525 (Virtex UltraScale+ VU9P, 4 x DDR4, PCIe Gen3 x16)`, `IsaBackend`, `test_batch_steps.py`, `test_autodecode.py`, `refs.py`, `RunVar`, `lens.py`, `quantize_mxu`, `LazyWeights`, `test_waits.py`?**
  _High betweenness centrality (0.063) - this node is a cross-community bridge._
- **Why does `board_config()` connect `board_config` to `qwen3.py`, `pathlib`, `SimTransport`, `test_target.py`, `test_host.py`, `test_qwen35_moe.py`, `test_host_runs.py`, `_cfg`, `test_chatmoe.py`, `test_offload_server.py`, `model_dir`, `test_qwen35.py`, `MTPDecoder`, `Spec`, `test_vops.py`, `runtime.py`, `load_spec`, `test_gemma4_moe.py`, `Spec`, `Machine`, `Board`, `chat.py`, `main`, `board.py`, `mtp_decode.py`, `test_smolvla_policy.py`, `prefill.py`, `test_smolvla_text.py`, `cmd_em`, `target.py`, `test_lfm2_moe.py`, `Config`, `XdmaTransport`, `parametrize`, `test_validate.py`, `Image`, `test_tiled.py`, `dataflow.py`, `StubEngine`, `test_lens.py`, `_fake_w`, `test_smolvla_tower.py`, `op_checks`, `Spec`, `test_qual_refs.py`, `host/__init__.py`, `_tiny`, `test_autodecode.py`, `lens.py`, `smolvla.py`, `vpu_hack.py`, `test_waitw_rtl.py`, `test_waits.py`, `chatmoe.py`?**
  _High betweenness centrality (0.044) - this node is a cross-community bridge._
- **Why does `Config` connect `Config` to `qwen3.py`, `pathlib`, `Affine`, `test_target.py`, `test_qwen35_moe.py`, `test_compiler.py`, `test_vops.py`, `BendMachine`, `.__init__`, `Spec`, `test_loadcal.py`, `runtime.py`, `load_spec`, `test_stream.py`, `test_waitw.py`, `VisionReference`, `Spec`, `Engine`, `test_mx.py`, `Board`, `Image`, `Machine`, `board.py`, `chat.py`, `_fit_imem`, `test_smolvla_text.py`, `test_quant.py`, `target.py`, `SimError`, `board_config`, `Image`, `current`, `CompileError`, `Image`, `Spec`, `Spec`, `test_smolvla_tower.py`, `IsaBackend`, `Spec`, `test_isa.py`, `host/__init__.py`, `test_se_vpu.py`, `wait_counts`, `test_autodecode.py`, `smolvla.py`, `stream_program`, `test_waitw_rtl.py`, `test_waits.py`?**
  _High betweenness centrality (0.041) - this node is a cross-community bridge._
- **Are the 117 inferred relationships involving `Engine` (e.g. with `Chat` and `main()`) actually correct?**
  _`Engine` has 117 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `board_config()` (e.g. with `D2. `opentpu/target.py`, the one loader` and `The four layers of a target`) actually correct?**
  _`board_config()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 44 inferred relationships involving `Config` (e.g. with `3.1 The ISA simulator` and `D2. `opentpu/target.py`, the one loader`) actually correct?**
  _`Config` has 44 INFERRED edges - model-reasoned connections that need verification._
- **What connects `OL_WORK`, `OL_MACROS`, `PLATFORM_DIR` to the rest of the system?**
  _502 weakly-connected nodes found - possible documentation gaps or missing edges._