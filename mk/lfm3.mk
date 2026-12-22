# Liquid LFM3-VL text decoder (QD_ARCH_LFM3, docs/lfm3.md): config and tensor
# check, forward graph and adapter. Attention, norms and projections are the
# shared q35_* and mg15_* kernels; only the gated short convolution is its own.
ENGINE_SOURCES += src/lfm3_config.c src/lfm3_graph.c src/lfm3_draft.c src/affine_quantize.c src/lfm3.c
STAGE_AIR += build/lfm3.air

LFM3_MODEL ?= $(HOME)/models/LFM3-VL-2B-MLX-4bit
LFM3_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python

ifeq ($(shell uname -s),Darwin)
build/lfm3_config_test: LDFLAGS += -framework Foundation -framework Metal
endif
build/lfm3_config_test: $(OBJ)/tests/lfm3_config_test.o $(OBJ)/src/affine_quantize.o \
    $(filter-out $(OBJ)/src/check.o,$(PLAN)) $(CHECKPOINT) Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) $(JSON_LIBS) -lm -o $@

.PHONY: lfm3-config-test lfm3-chat-test
lfm3-config-test: build/lfm3_config_test
	build/lfm3_config_test
portable-test: lfm3-config-test

# Needs the checkpoint's tokenizer and template, not its weights.
lfm3-chat-test: build/chat_cli
	$(LFM3_PYTHON) -I tests/lfm3_chat_test.py "$(LFM3_MODEL)" build/chat_cli

# Logits against mlx-vlm: the reference and the comparison need
# the GPU and the real checkpoint.
.PHONY: lfm3-reference lfm3-oracle-test
LFM3_REFERENCE ?= build/lfm3-reference-$(notdir $(LFM3_MODEL)).npz
lfm3-reference:
	$(LFM3_PYTHON) tests/lfm3_oracle.py reference "$(LFM3_MODEL)" "$(LFM3_REFERENCE)"
lfm3-oracle-test: build/qwen35_cli build/stages.metallib
	$(LFM3_PYTHON) tests/lfm3_oracle.py compare "$(LFM3_MODEL)" "$(LFM3_REFERENCE)" build/qwen35_cli build/stages.metallib

.PHONY: lfm3-vision-test
lfm3-vision-test: build/lfm3_vision_cli
	$(LFM3_PYTHON) tests/lfm3_oracle.py vision "$(LFM3_MODEL)" build/lfm3_vision_cli
.PHONY: lfm3-state-test
LFM3_DRAFT ?= $(HOME)/models/LFM3-VL-2B-DFlash2
lfm3-state-test: build/stream_cli build/stages.metallib
	$(LFM3_PYTHON) tests/lfm3_state_test.py "$(LFM3_MODEL)" "$(LFM3_DRAFT)" build/stream_cli build/stages.metallib

# Step costs by row count and kernel, the source of the draft width slope.
build/lfm3_step_bench: $$(filter-out $(OBJ)/src/lfm3.o,$$(ENGINE_OBJECTS)) $(OBJ)/tests/lfm3_step_bench.o
	$(CC) $(LDFLAGS) $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@
