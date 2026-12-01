# openTPU on the Alveo U250 (xcu250-figd2104-2L-e: four 16 GB DDR4-2400 ECC RDIMMs, PCIe Gen3 x16;
# docs/alveo_u250.md; README.md here). The card comes from targets/alveo-u250.toml and
# boards/bcu1525/scripts/make_wg.py's board table; the flow is the BCU1525 WG one (IMAGE=wg) with
# this directory's pin, floorplan and top constraints.
#   make lint       offline: the target tests (tests/test_target.py, tests/test_bcuwg_build.py) and,
#                   with verilator, the top at the U250's defines (OTPU_WG_ECC: the RDIMMs' 72-bit
#                   ports) against the block design's stand-in
#   make pins       regenerate constraints/alveo_u250_wg_{pins,clocks}.xdc from AMD's U250 board
#                   file (scripts/gen_pins.py; U250_XSA: the Vitis platform's hw.xsa)
#   make bd         the block design only (run_vivado.sh STEP=bd): the MIGs, XDMA and clocks,
#                   validate_bd_design, bd_wg.tcl's checks; minutes, no synthesis
#   make synth      synthesis and its reports (STEP=synth; 100 MHz, JOBS 2, SYNTH_THREADS 4: the
#                   low-load defaults)
#   make impl       the implementation of a finished synthesis (STEP=impl), then otpu.bit
#   make bit        synthesis and implementation in one call (STEP unset)
#   make program    (bring-up; docs/alveo_u250.md "Programming") the card's persistent flash image:
#                   sudo xbmgmt program -d $(BDF) --image $(OUT)/otpu.mcs -b SHELL. PERSISTENT (the
#                   Xilinx shell goes; xbmgmt program --revert-to-golden, over PCIe, puts it back
#                   only while a management function enumerates). A full bitstream (our own PCIe and
#                   MIGs) cannot be an XRT user image: the card boots it as its base image. BDF is
#                   the stock shell's management function (the openTPU image's single PF is .0 too).
#   make jtag       the same image over the micro-USB JTAG port instead (scripts/load_jtag.py):
#                   volatile, the flash is untouched; JPROGRAM (--boot) or a power cycle puts the
#                   flash's image back. The way to run it without risking the card.
#   make selftest   otpu-selftest against the card (after a power cycle), on /dev/xdma0
#   make bringup    the whole host bring-up under a governor guard (boards/bcu1525/scripts/
#                   wg_bringup.py up: RESUME, the GO, the DIMMs, a quick memory test, the
#                   self-test, then SAFE). BRINGUP_ARGS adds its options, e.g. --hold 40 to keep
#                   the card RUN, or --serial S --part 'xcu250*' --board alveo-u250 to use JTAG.
ROOT := $(abspath ../..)
PYTHON ?= /usr/anaconda3/bin/python
OUT ?= $(ROOT)/build/vivado_alveo_u250_wg
BIT ?= $(OUT)/otpu.bit
MCS ?= $(OUT)/otpu.mcs
JOBS ?= 2
SYNTH_THREADS ?= 4
CORE_MHZ ?= 100
BDF ?= 0000:01:00.0
DEV ?= /dev/xdma0
JTAG_ARGS ?=
BRINGUP_OUT ?= $(ROOT)/build/u250_bringup
BRINGUP_ARGS ?= --no-jtag --no-bmc --no-trips
RUN = OUT_DIR=$(OUT) JOBS=$(JOBS) SYNTH_THREADS=$(SYNTH_THREADS) CORE_MHZ=$(CORE_MHZ) PYTHON=$(PYTHON)

.PHONY: lint pins bd synth impl bit program jtag selftest bringup

lint:
	$(PYTHON) -m pytest -q $(ROOT)/tests/test_target.py $(ROOT)/tests/test_bcuwg_build.py

pins:
	$(PYTHON) scripts/gen_pins.py

bd:
	$(RUN) STEP=bd ./run_vivado.sh

synth:
	$(RUN) STEP=synth ./run_vivado.sh

impl:
	$(RUN) STEP=impl ./run_vivado.sh

bit:
	$(RUN) ./run_vivado.sh

program:
	sudo /opt/xilinx/xrt/bin/xbmgmt program -d $(BDF) --image $(MCS) -b SHELL

jtag:
	PYTHONPATH=$(ROOT) $(PYTHON) scripts/load_jtag.py --bit $(BIT) $(JTAG_ARGS)

selftest:                  # _control (registers) is root-only: the host's udev rules
	OTPU_TARGET=alveo-u250 PYTHONPATH=$(ROOT) sudo -E $(PYTHON) \
	  -m opentpu.host.selftest --backend board --dev $(DEV)

bringup:
	OTPU_TARGET=alveo-u250 PYTHONPATH=$(ROOT) sudo -E $(PYTHON) \
	  $(ROOT)/boards/bcu1525/scripts/wg_bringup.py up --out $(BRINGUP_OUT) --dev $(DEV) \
	  $(BRINGUP_ARGS)
