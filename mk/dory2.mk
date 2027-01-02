# NVIDIA Nemotron-Labs-Dory2.0 (QD_ARCH_DORY2, docs/dory2.md): config, weight
# conversion, forward graph and adapter. The convolution is NemoChonk's, attention
# is Glimmer's and the projections are shared.
ENGINE_SOURCES += src/microscaled.c src/dory2_config.c src/dory2_weights.c src/dory2_graph.c src/dory2.c
STAGE_AIR += build/dory2.air

DORY2_MODEL ?= $(HOME)/models/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4
DORY2_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python

ifeq ($(shell uname -s),Darwin)
build/dory2_test: LDFLAGS += -framework Foundation -framework Metal -framework IOKit
endif
build/dory2_test: $(OBJ)/tests/dory2_test.o $(filter-out $(OBJ)/src/check.o,$(PLAN)) \
    $(CHECKPOINT) Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) $(JSON_LIBS) -lm -o $@

.PHONY: dory2-test
dory2-test: build/dory2_test
	build/dory2_test
portable-test: dory2-test

# Needs the checkpoint's tokenizer and template, not its weights.
.PHONY: dory2-chat-test
dory2-chat-test: build/tokenizer_cli build/chat_cli
	$(DORY2_PYTHON) -I tests/nemotron_h_chat_test.py "$(DORY2_MODEL)"

# Scores and state against tests/dory2_reference.py. Only the run needs the GPU.
build/dory2_probe: $$(filter-out $(OBJ)/src/dory2.o,$$(ENGINE_OBJECTS)) $(OBJ)/tests/dory2_probe.o
	$(CC) $(LDFLAGS) $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@
.PHONY: dory2-prepare dory2-gpu-test dory2-compare
dory2-prepare: build/stream_cli build/dory2_probe build/stages.metallib
	$(DORY2_PYTHON) tests/dory2_gpu.py prepare "$(DORY2_MODEL)" build/dory2-gpu
dory2-gpu-test:
	sh tests/qwen35_gpu_guard.sh $(DORY2_PYTHON) tests/dory2_gpu.py run "$(DORY2_MODEL)" build/dory2-gpu
dory2-compare:
	$(DORY2_PYTHON) tests/dory2_gpu.py compare "$(DORY2_MODEL)" build/dory2-gpu
