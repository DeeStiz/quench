# NemoChonk routed-expert layout spike (docs/nemochonk.md#expert-layout): a
# Metal harness on synthetic experts, not wired into the engine. These goals
# only build the harness and write about 5 GB of synthetic data (CPU); run it
# with tools/nemochonk_expert_layout.sh inside quench-build gpu.
ifeq ($(shell uname -s),Darwin)
build/nemochonk_expert_layout: tools/nemochonk_expert_layout.m mk/nemochonk_layout.mk
	@mkdir -p $(@D)
	$(CC) -O2 -fobjc-arc -Wall -Wextra -framework Foundation -framework Metal $< -o $@

build/expert-layout/data/ref_q4.npy: tools/nemochonk_expert_layout.py
	$(PYTHON) -I $< selftest
	$(PYTHON) -I $< gen build/expert-layout/data
endif
