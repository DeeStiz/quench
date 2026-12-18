# NemoChonk routed-expert layout spike (docs/nemochonk.md#expert-layout): a
# Metal harness on synthetic experts, not wired into the engine. The run
# submits GPU work, so it is not a CPU goal; on the configured Mac:
#   quench-build gpu --consumers-paused -- make nemochonk-expert-layout
# It writes about 5 GB of synthetic codes to build/expert-layout/data first.
ifeq ($(shell uname -s),Darwin)
build/nemochonk_expert_layout: tools/nemochonk_expert_layout.m mk/nemochonk_layout.mk
	$(CC) -O2 -fobjc-arc -Wall -Wextra -framework Foundation -framework Metal $< -o $@

build/expert-layout/data/ref_q4.npy: tools/nemochonk_expert_layout.py
	$(PYTHON) -I $< selftest
	$(PYTHON) -I $< gen build/expert-layout/data

.PHONY: nemochonk-expert-layout
nemochonk-expert-layout: build/nemochonk_expert_layout build/expert-layout/data/ref_q4.npy
	tools/nemochonk_expert_layout.sh $(PYTHON) build/expert-layout/data 5
endif
