# openTPU on the Alveo U50 (xcu50-fsvh2104-2-e: 8 GB HBM2, two SLRs, PCIe Gen3 x16; docs/alveo_u50.md)
#
# The port's first stage: the machine (targets/alveo-u50.toml), the host stack and the pin
# constraints. The block design (hbm_memory_subsystem_v2_0 in place of the four MIGs), the top's
# OTPU_WG_HBM variant and the 2-SLR floorplan are the next stage; docs/alveo_u50.md section 6.
#
#   make pins   regenerate constraints/alveo_u50_wg_{pins,clocks}.xdc from AMD's U50 board file
#               (scripts/gen_pins.py; U50_XSA: the Vitis platform's hw.xsa)
#   make lint   the target tests (tests/test_target.py: the machine, its channels and AW)
ROOT := $(abspath ../..)
PYTHON ?= /usr/anaconda3/bin/python

.PHONY: pins lint

pins:
	$(PYTHON) scripts/gen_pins.py $(if $(U50_XSA),--xsa $(U50_XSA))

lint:
	cd $(ROOT) && $(PYTHON) -m pytest -q tests/test_target.py
