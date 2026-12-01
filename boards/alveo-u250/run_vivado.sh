#!/usr/bin/env bash
# Build the openTPU bitstream for the Alveo U250 (xcu250-figd2104-2L-e) in Vivado batch mode
# (docs/alveo_u250.md). The board's card comes from targets/alveo-u250.toml and make_wg.py's table:
# four 16 GB DDR4-2400 x4 ECC RDIMMs (MTA18ASF2G72PZ-2G3) through AMD's MIG, XDMA Gen3 x16, one
# slice of WG 8 (S 1, 8 channels, 64 GiB); the RTL and the block design are the BCU1525 WG ones
# (boards/bcu1525/vivado/create_project_wg.tcl, bd_wg.tcl), the pin/floorplan/top constraints this
# directory's.
#
# The defaults are a low-load development build (the card's power budget and this host's): 100 MHz
# core (WG_SLR 2), JOBS 2 (at most two runs at once: the MIGs' IP run and the top's synthesis) and
# SYNTH_THREADS 4, Vivado's default strategies (FAST=1). A production run takes FAST=0, more
# threads and CORE_MHZ 120 or 150 (an even divide of the 1200 MHz VCO).
#
# Knobs (the environment, as boards/bcu1525/run_vivado.sh's IMAGE=wg):
#   OUT_DIR (build/vivado_alveo_u250_wg)   JOBS (2)   SYNTH_THREADS (4)   CORE_MHZ (100)
#   STEP=bd|synth|impl   WG_SLR=0|1|2|3 (the slice's SLR, make_wg.py --slr: the default 2)
#   RLY=N0,N1,N2,N3 (each DIMM's bridge pipelines: the default follows WG_SLR)
#   WG_SET="K=V ..." (make_wg.py --set)   WG_TARGET (alveo-u250, or a variant: alveo-u250:bhw)
#   WG_FP=soft|hard|none (the slice's pblock)   WG_MMCM=site|none (the clock wizard's MMCM)
#   WG_MXU_COLS0="3 4 ..." (slice 0's MXU DSPs on those DSP48E2 columns)
#   WG_HRS / WG_PRS / WG_MIGKO (bd_wg.tcl / bcu1525_wg_place_pre.tcl; empty: their defaults)
#   WG_STOP=synth|link (stop after synthesis, or after the implementation's link and checks)
#   PCIE_LANES=16|8   FAST=1|0   PREFLIGHT=1|0   BUILD_ID (the governor's image id)
#   VIVADO (vivado)   PYTHON (python3; the Makefile's anaconda one has numpy and the host stack)
#   OTPU_IP_CACHE (the IP cache; empty disables it, as b15's patch needs)
# STEP=bd stops after the block design (create_project_wg.tcl: validate_bd_design and bd_wg.tcl's
# checks), in minutes and without synthesis. STEP=synth then STEP=impl run the two halves on this
# host (each Vivado's memory); IMPL_ALONE=1 runs impl_1's runme.sh without a Vivado holding the
# project, then the reports and the bitstream. IMPL_TO=STEP runs impl_1 to that step only.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
tname="${WG_TARGET:-alveo-u250}"
# a target or its variant (alveo-u250:bhw: opentpu.target and make_wg.py --target take it)
case "${tname%%:*}" in alveo-u250) ;; *) echo "run_vivado: invalid WG_TARGET=$tname (alveo-u250...)" >&2; exit 2 ;; esac
out="${OUT_DIR:-$root/build/vivado_alveo_u250_wg}"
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
export OTPU_WG_FP="${WG_FP:-soft}"    # the slice's pblock (constraints/alveo_u250_wg_floorplan.tcl)
export OTPU_WG_OUT="$out"             # the floorplan's wg_params.tcl (make_wg.py's) is here
export OTPU_WG_ROOT="$root"           # the tree
export OTPU_WG_MIGMAP="${WG_MIGMAP:-${OTPU_WG_MIGMAP:-}}"  # the MIGs' address map (vivado/mig_map.tcl)
export OTPU_WG_MIGRD="${WG_MIGRD:-${OTPU_WG_MIGRD:-}}"     # the MIGs' reads in flight (bd_wg.tcl)
export OTPU_WG_STOP="${WG_STOP:-${OTPU_WG_STOP:-}}"
export OTPU_WG_MXU_COLS0="${WG_MXU_COLS0:-${OTPU_WG_MXU_COLS0:-}}"
export OTPU_WG_MMCM="${WG_MMCM:-${OTPU_WG_MMCM:-}}"
export OTPU_WG_CDG="${WG_CDG:-${OTPU_WG_CDG:-}}"
export OTPU_WG_MIGKO="${WG_MIGKO:-${OTPU_WG_MIGKO:-}}"
export OTPU_WG_MIGKO_W="${WG_MIGKO_W:-${OTPU_WG_MIGKO_W:-}}"
export OTPU_WG_PRS="${WG_PRS:-${OTPU_WG_PRS:-}}"
export OTPU_WG_HRS="${WG_HRS:-${OTPU_WG_HRS:-}}"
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
          -tclargs xcu250-figd2104-2L-e) > "$out/preflight.log" 2>&1; then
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
    grep -q "^bd_wg: four DIMMs" "$out/create_project_wg.log" || { echo "run_vivado: STEP=bd: bd_wg.tcl did not finish ($out/create_project_wg.log)" >&2; exit 1; }
    echo "done: block design ($out/create_project_wg.log)"; exit 0
  fi
  run "$root/boards/bcu1525/vivado/build.tcl" "$out" "$jobs" "${STEP:-full}" "${IMPL_STRATEGY:-}"
fi
if [[ "${STEP:-}" == synth ]]; then echo "done: synthesis ($out/reports/synth_*.rpt; STEP=impl next)"; exit 0; fi
if [[ -n "$OTPU_IMPL_TO" ]]; then echo "done: impl_1 to $OTPU_IMPL_TO"; exit 0; fi
echo "done: $out/otpu.bit"
