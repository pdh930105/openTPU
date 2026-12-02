#!/usr/bin/env bash
# Build the openTPU bitstream for the Alveo U50 (xcu50-fsvh2104-2-e) in Vivado batch mode
# (docs/alveo_u50.md). The board's card comes from targets/alveo-u50.toml and make_wg.py's table:
# 8 GB of HBM2 through AMD's plain "hbm:1.0" IP (no MIG and no DDR4), XDMA Gen3 x16, one slice of
# WG 8 (S 1, 8 channels x 1 GiB); the RTL and the block design are this board's
# (boards/bcu1525/vivado/create_project_wg.tcl, boards/alveo-u50/vivado/bd_wg_u50.tcl), the
# pin/floorplan/top constraints this directory's.
#
# The defaults are a low-load development build (the card's power budget and this host's): 100 MHz
# core (WG_SLR 1), JOBS 2 (at most two runs at once: the HBM IP's run and the top's synthesis) and
# SYNTH_THREADS 4, Vivado's default strategies (FAST=1). A production run takes FAST=0, more
# threads and CORE_MHZ 150 (an even divide of the 1200 MHz VCO; 100 first: the two SLRs are the
# timing risk).
#
# Knobs (the environment, as boards/bcu1525/run_vivado.sh's IMAGE=wg):
#   OUT_DIR (build/vivado_alveo_u50_wg)   JOBS (2)   SYNTH_THREADS (4)   CORE_MHZ (100)
#   STEP=bd|synth|impl   WG_SLR=0|1 (the slice's SLR, make_wg.py --slr: the default 1)
#   RLY=N0,N1,N2,N3 (each pair's bridge pipelines: the default follows WG_SLR)
#   WG_SET="K=V ..." (make_wg.py --set)   WG_TARGET (alveo-u50, or a variant: alveo-u50:bhw)
#   WG_FP=soft|hard|none (the slice's pblock)   WG_MMCM=site|none (the clock wizard's MMCM)
#   WG_MXU_COLS0="3 4 ..." (slice 0's MXU DSPs on those DSP48E2 columns)
#   WG_STOP=synth|link (stop after synthesis, or after the implementation's link and checks)
#   PCIE_LANES=16|8   FAST=1|0   PREFLIGHT=1|0   BUILD_ID (the governor's image id)
#   OTPU_NO_MCS=1 (the bitstream only: the U50's flash layout is unread; 0 makes an .mcs)
#   VIVADO (vivado)   PYTHON (python3; the Makefile's anaconda one has numpy and the host stack)
#   OTPU_IP_CACHE (the IP cache; empty disables it, as b15's patch needs)
# STEP=bd stops after the block design (create_project_wg.tcl: validate_bd_design and bd_wg_u50.tcl's
# checks), in minutes and without synthesis. STEP=synth then STEP=impl run the two halves on this
# host (each Vivado's memory); IMPL_ALONE=1 runs impl_1's runme.sh without a Vivado holding the
# project, then the reports and the bitstream. IMPL_TO=STEP runs impl_1 to that step only.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
tname="${WG_TARGET:-alveo-u50}"
# a target or its variant (alveo-u50:bhw: opentpu.target and make_wg.py --target take it)
case "${tname%%:*}" in alveo-u50) ;; *) echo "run_vivado: invalid WG_TARGET=$tname (alveo-u50...)" >&2; exit 2 ;; esac
out="${OUT_DIR:-$root/build/vivado_alveo_u50_wg}"
jobs="${JOBS:-2}"
synth_threads="${SYNTH_THREADS:-4}"
core_mhz="${CORE_MHZ:-100}"
vivado_bin="${VIVADO:-vivado}"
py="${PYTHON:-python3}"
build_id="${BUILD_ID:-$(cat "$root/COMMIT" 2>/dev/null || git -C "$root" rev-parse HEAD 2>/dev/null || true)}"
build_id="${build_id:0:8}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"             # absolute: the runs' Vivados work in their own directories
export OTPU_IP_CACHE="${OTPU_IP_CACHE-$HOME/.cache/otpu-vivado-ip}"
export OTPU_FAST="${FAST:-1}"         # low-load: Vivado's default strategies
export PCIE_LANES="${PCIE_LANES:-16}"
export OTPU_WG_FP="${WG_FP:-soft}"    # the slice's pblock (constraints/alveo_u50_wg_floorplan.tcl)
export OTPU_WG_OUT="$out"             # the floorplan's wg_params.tcl (make_wg.py's) is here
export OTPU_WG_ROOT="$root"           # the tree
export OTPU_WG_STOP="${WG_STOP:-${OTPU_WG_STOP:-}}"
export OTPU_WG_MXU_COLS0="${WG_MXU_COLS0:-${OTPU_WG_MXU_COLS0:-}}"
export OTPU_WG_MMCM="${WG_MMCM:-${OTPU_WG_MMCM:-}}"
export OTPU_WG_CDG="${WG_CDG:-${OTPU_WG_CDG:-}}"
# the U50 image is a full custom base image and the card's flash layout (part, size, bus width,
# base-image address) has not been read: the .bit is the artifact (docs/alveo_u50.md section 7)
export OTPU_NO_MCS="${OTPU_NO_MCS:-1}"
if [[ "$OTPU_NO_MCS" == 1 ]]; then rm -f "$out/otpu.mcs"; fi
export OTPU_IMPL_TO="${IMPL_TO:-}"
if [[ -n "$synth_threads" ]]; then export OTPU_SYNTH_THREADS="$synth_threads"; fi
run() { local script="$1"; shift
  "$vivado_bin" -mode batch -nojournal -log "$out/$(basename "$script" .tcl).log" -source "$script" -tclargs "$@"; }
if [[ "${PREFLIGHT:-1}" != 0 ]]; then
  if ! command -v "$vivado_bin" > /dev/null; then
    echo "run_vivado: no vivado on PATH (source <Vivado>/settings64.sh, or /etc/profile.d/eda-tools.sh)" >&2
    exit 2
  fi
  if ! (cd "$out" && "$vivado_bin" -mode batch -nojournal -nolog -source "$root/boards/bcu1525/scripts/preflight.tcl" \
          -tclargs xcu50-fsvh2104-2-e) > "$out/preflight.log" 2>&1; then
    grep -E "PREFLIGHT|ERROR" "$out/preflight.log" >&2 || tail -20 "$out/preflight.log" >&2
    echo "run_vivado: preflight failed ($out/preflight.log); PREFLIGHT=0 skips it" >&2
    exit 2
  fi
  grep "PREFLIGHT ok" "$out/preflight.log" >&2
fi
if [[ "${STEP:-}" == impl && "${IMPL_ALONE:-0}" == 1 ]]; then
  run "$root/boards/bcu1525/vivado/build.tcl" "$out" "$jobs" impl-scripts "${IMPL_STRATEGY:-}"
  echo "impl_1: $out/otpu.runs/impl_1/runme.log"
  (. "$out/impl_env.sh" && cd "$out/otpu.runs/impl_1" && ./runme.sh > /dev/null 2>&1) || true
  if [[ -n "$OTPU_IMPL_TO" ]]; then
    if [[ ! -e "$out/otpu.runs/impl_1/.$OTPU_IMPL_TO.end.rst" ]]; then
      echo "run_vivado: impl_1 did not finish $OTPU_IMPL_TO ($out/otpu.runs/impl_1/runme.log)" >&2; exit 1
    fi
    echo "done: impl_1 to $OTPU_IMPL_TO"; exit 0
  fi
  run "$root/boards/bcu1525/vivado/build.tcl" "$out" "$jobs" post
elif [[ "${STEP:-}" == impl ]]; then
  run "$root/boards/bcu1525/vivado/build.tcl" "$out" "$jobs" impl "${IMPL_STRATEGY:-}"
else
  wg_args=(--core-mhz "$core_mhz" --target "$tname")
  if [[ -n "${WG_SLR:-}" ]]; then wg_args+=(--slr "$WG_SLR"); fi
  if [[ -n "${RLY:-}" ]]; then wg_args+=(--rly "$RLY"); fi
  for kv in ${WG_SET:-}; do wg_args+=(--set "$kv"); done
  PYTHONPATH="$root" "$py" "$root/boards/bcu1525/scripts/make_wg.py" "$out" "${wg_args[@]}"
  run "$root/boards/bcu1525/vivado/create_project_wg.tcl" "$out"
  if [[ "${STEP:-}" == bd ]]; then
    grep -q "^bd_wg_u50:" "$out/create_project_wg.log" || { echo "run_vivado: STEP=bd: bd_wg_u50.tcl did not finish ($out/create_project_wg.log)" >&2; exit 1; }
    echo "done: block design ($out/create_project_wg.log)"; exit 0
  fi
  run "$root/boards/bcu1525/vivado/build.tcl" "$out" "$jobs" "${STEP:-full}" "${IMPL_STRATEGY:-}"
fi
if [[ "${STEP:-}" == synth ]]; then echo "done: synthesis ($out/reports/synth_*.rpt; STEP=impl next)"; exit 0; fi
if [[ -n "$OTPU_IMPL_TO" ]]; then echo "done: impl_1 to $OTPU_IMPL_TO"; exit 0; fi
echo "done: $out/otpu.bit"
