# openTPU on the Alveo U50 (xcu50-fsvh2104-2-e: 8 GB HBM2, two SLRs, PCIe Gen3 x16; docs/alveo_u50.md)
#
# The machine (targets/alveo-u50.toml), the host stack, the pin constraints, the HBM block design
# (boards/alveo-u50/vivado/bd_wg_u50.tcl), the top's OTPU_WG_HBM variant and the 2-SLR floorplan;
# docs/alveo_u50.md. The flow is the BCU1525 WG one (IMAGE=wg) with this directory's constraints.
#
#   make pins   regenerate constraints/alveo_u50_wg_{pins,clocks}.xdc from AMD's U50 board file
#               (scripts/gen_pins.py; U50_XSA: the Vitis platform's hw.xsa)
#   make lint   the target tests (tests/test_target.py, tests/test_bcuwg_build.py) and, with
#               verilator, the top at the U50's defines against the block design's stand-in
#   make bd     the block design only (run_vivado.sh STEP=bd): XDMA, the HBM, the clocks,
#               validate_bd_design, bd_wg_u50.tcl's checks; minutes, no synthesis
#   make synth  synthesis and its reports (STEP=synth; 100 MHz, JOBS 2, SYNTH_THREADS 4: the
#               low-load defaults)
#   make impl   the implementation of a finished synthesis (STEP=impl), then otpu.bit (no .mcs:
#               the U50 build is OTPU_NO_MCS=1, docs/alveo_u50.md section 7)
#   make bit    synthesis and implementation in one call (STEP unset)
#   make program (bring-up; docs/alveo_u50.md "Programming") the card's persistent flash image:
#               sudo xbmgmt program -d $(BDF) --image $(OUT)/otpu.mcs -b SHELL. PERSISTENT (the
#               Xilinx shell goes). The U50 has NO JTAG, so this is the only way onto the card, and
#               the golden-image recovery path is unverified: do not run it without a decision.
#               The build emits no .mcs until the card's flash layout is read, so this target needs
#               an MCS=... from that check (it refuses otherwise).
ROOT := $(abspath ../..)
PYTHON ?= /usr/anaconda3/bin/python
OUT ?= $(ROOT)/build/vivado_alveo_u50_wg
BIT ?= $(OUT)/otpu.bit
MCS ?= $(OUT)/otpu.mcs
JOBS ?= 2
SYNTH_THREADS ?= 4
CORE_MHZ ?= 100
BDF ?= 0000:05:00.0
RUN = OUT_DIR=$(OUT) JOBS=$(JOBS) SYNTH_THREADS=$(SYNTH_THREADS) CORE_MHZ=$(CORE_MHZ) PYTHON=$(PYTHON)

.PHONY: pins lint bd synth impl bit program

pins:
	$(PYTHON) scripts/gen_pins.py $(if $(U50_XSA),--xsa $(U50_XSA))

lint:
	$(PYTHON) -m pytest -q $(ROOT)/tests/test_target.py $(ROOT)/tests/test_bcuwg_build.py

bd:
	$(RUN) STEP=bd ./run_vivado.sh

synth:
	$(RUN) STEP=synth ./run_vivado.sh

impl:
	$(RUN) STEP=impl ./run_vivado.sh

bit:
	$(RUN) ./run_vivado.sh

program:
	@test -f "$(MCS)" || { echo "program: no $(MCS) (the U50 build is OTPU_NO_MCS=1: the .bit only); read the card's flash layout first, docs/alveo_u50.md section 7"; exit 2; }
	sudo /opt/xilinx/xrt/bin/xbmgmt program -d $(BDF) --image $(MCS) -b SHELL
