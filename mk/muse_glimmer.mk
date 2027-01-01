# Muse Glimmer 1.5 text tower (packed INT4, or MLX affine through mk/affine.mk).
ENGINE_SOURCES += src/muse_glimmer_config.c src/muse_glimmer_graph.c src/muse_glimmer_park.c src/muse_glimmer_draft.c src/muse_glimmer.c \
  src/muse_glimmer_prefix.c src/park_store.c
STAGE_AIR += build/muse_glimmer.air

MUSE_GLIMMER_MODEL ?= $(HOME)/models/Muse-Glimmer-1.5-30B-INT4

build/muse_glimmer_config_test: $(OBJ)/tests/muse_glimmer_config_test.o \
    $(OBJ)/src/muse_glimmer_config.o $(OBJ)/src/muse_glimmer_draft.o $(OBJ)/src/muse_glimmer_graph.o \
    $(OBJ)/src/affine_format.o $(OBJ)/src/int8_prefill.o $(OBJ)/src/hardware_common.o \
    $(OBJ)/src/scratch_pool.o $(OBJ)/src/decode_graph.o $(CHECKPOINT) Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) $(JSON_LIBS) -lm -o $@

.PHONY: muse-glimmer-config-test muse-glimmer-tokenizer-test muse-glimmer-chat-test
muse-glimmer-config-test: build/muse_glimmer_config_test
	./build/muse_glimmer_config_test
portable-test: muse-glimmer-config-test

muse-glimmer-tokenizer-test: build/tokenizer_cli
	$(PYTHON) tests/muse_glimmer_tokenizer_test.py "$(MUSE_GLIMMER_MODEL)" build/tokenizer_cli

muse-glimmer-chat-test: build/chat_cli build/tokenizer_cli
	$(PYTHON) tests/muse_glimmer_chat_test.py "$(MUSE_GLIMMER_MODEL)" build/chat_cli

.PHONY: muse-glimmer-park-test
muse-glimmer-park-test: build/muse_glimmer_park_test
	$<
build/muse_glimmer_park_test: $(OBJ)/tests/muse_glimmer_park_test.o $(OBJ)/src/muse_glimmer_park.o \
    $(OBJ)/src/park_store.o
	$(CC) $(LDFLAGS) $^ -o $@
portable-test: muse-glimmer-park-test

# Conversations saved to disk (--save-conversations), with synthetic caches.
.PHONY: muse-glimmer-chats-test
muse-glimmer-chats-test: build/muse_glimmer_chats_test
	$<
build/muse_glimmer_chats_test: $(OBJ)/tests/muse_glimmer_chats_test.o \
    $(OBJ)/src/muse_glimmer_park.o $(OBJ)/src/muse_glimmer_prefix.o $(OBJ)/src/park_store.o
	$(CC) $(LDFLAGS) $^ -o $@
portable-test: muse-glimmer-chats-test

.PHONY: muse-glimmer-prefix-test
muse-glimmer-prefix-test: build/muse_glimmer_prefix_test
	$<
build/muse_glimmer_prefix_test: $(OBJ)/tests/muse_glimmer_prefix_test.o \
    $(OBJ)/src/muse_glimmer_park.o $(OBJ)/src/muse_glimmer_prefix.o $(OBJ)/src/park_store.o
	$(CC) $(LDFLAGS) $^ -o $@
portable-test: muse-glimmer-prefix-test

# The adapter on a recording stage. The test includes src/muse_glimmer.c.
.PHONY: muse-glimmer-request-test
muse-glimmer-request-test: build/muse_glimmer_request_test
	$<
build/muse_glimmer_request_test: $(OBJ)/tests/muse_glimmer_request_test.o $(OBJ)/src/muse_glimmer_config.o \
    $(OBJ)/src/muse_glimmer_draft.o $(OBJ)/src/muse_glimmer_graph.o $(OBJ)/src/muse_glimmer_park.o \
    $(OBJ)/src/muse_glimmer_prefix.o $(OBJ)/src/park_store.o $(OBJ)/src/scratch_pool.o $(OBJ)/src/decode_graph.o \
    $(CHECKPOINT) $(OBJ)/src/dflash.o $(OBJ)/src/logit_sampler.o $(OBJ)/src/score_groups.o $(OBJ)/src/turn_state.o \
    $(OBJ)/src/affine_format.o $(OBJ)/src/int8_prefill.o $(OBJ)/src/hardware_common.o $(OBJ)/src/growing_kv.o
	$(CC) $(LDFLAGS) $(DEAD_STRIP_LDFLAGS) $^ $(JSON_LIBS) -lm -o $@
portable-test: muse-glimmer-request-test

# An MLX conversion against mlx-lm (GPU) and an FP32 pass (CPU, a few minutes
# per case). Run the reference and oracle goals in an exclusive GPU window.
MUSE_GLIMMER_MLX ?= $(HOME)/models/mlx-community/Muse-Glimmer-1.5-30B-oQ4e
MUSE_GLIMMER_DRAFT ?= $(HOME)/models/Muse-Glimmer-1.5-30B-INT4-assistant
MUSE_GLIMMER_SAVED ?= build/glimmer-$(notdir $(MUSE_GLIMMER_MLX))
.PHONY: muse-glimmer-reference muse-glimmer-truth muse-glimmer-oracle-test
muse-glimmer-reference: build/chat_cli
	$(AFFINE_PYTHON) tests/muse_glimmer_oracle.py mlx "$(MUSE_GLIMMER_MLX)" build/chat_cli "$(MUSE_GLIMMER_SAVED)-mlx.npz"

.PHONY: muse-glimmer-precision-test
muse-glimmer-precision-test:
	$(PYTHON) tools/glimmer_precision.py
portable-test: muse-glimmer-precision-test

.PHONY: muse-glimmer-reference-test
muse-glimmer-reference-test:
	$(AFFINE_PYTHON) tests/muse_glimmer_reference_test.py

.PHONY: muse-glimmer-choices-test
muse-glimmer-choices-test:
	$(PYTHON) tests/glimmer_choices_test.py
portable-test: muse-glimmer-choices-test

.PHONY: muse-glimmer-batch-test
muse-glimmer-batch-test:
	$(AFFINE_PYTHON) tests/glimmer_batch_test.py

.PHONY: muse-glimmer-quantize-test
muse-glimmer-quantize-test: build/affine_fit.dylib
	$(AFFINE_PYTHON) tests/glimmer_quantize_test.py

muse-glimmer-truth:
	$(AFFINE_PYTHON) tests/muse_glimmer_oracle.py truth "$(MUSE_GLIMMER_MLX)" "$(MUSE_GLIMMER_SAVED)-mlx.npz" "$(MUSE_GLIMMER_SAVED)-fp32.npz"
muse-glimmer-oracle-test: build/qwen35_cli build/stream_cli build/stages.metallib
	$(AFFINE_PYTHON) tests/muse_glimmer_oracle.py run "$(MUSE_GLIMMER_MLX)" "$(MUSE_GLIMMER_SAVED)-mlx.npz" "$(MUSE_GLIMMER_SAVED)-quench.npz" build "$(MUSE_GLIMMER_DRAFT)"
	$(AFFINE_PYTHON) tests/muse_glimmer_oracle.py compare "$(MUSE_GLIMMER_SAVED)-mlx.npz" "$(MUSE_GLIMMER_SAVED)-fp32.npz" "$(MUSE_GLIMMER_SAVED)-quench.npz"

# Wide draft blocks and plain decoding of a packed INT4 file, both scored with
# FP32, over the IDs mlx-lm made from the MLX file. stream_wide_cli gives every
# block its full width. The truth goal needs only the CPU, the test a GPU window.
.PHONY: muse-glimmer-wide-truth muse-glimmer-wide-test
build/stream_wide_cli: $$(filter-out $(OBJ)/src/muse_glimmer.o,$$(ENGINE_OBJECTS)) \
    $(OBJ)/tests/muse_glimmer_wide.o $(OBJ)/tests/stream_cli.o
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@
muse-glimmer-wide-truth:
	$(AFFINE_PYTHON) tests/muse_glimmer_oracle.py truth "$(MUSE_GLIMMER_MODEL)" "$(MUSE_GLIMMER_SAVED)-mlx.npz" build/glimmer-wide-fp32.npz
muse-glimmer-wide-test: build/stream_wide_cli build/stages.metallib
	$(AFFINE_PYTHON) tests/muse_glimmer_oracle.py wide "$(MUSE_GLIMMER_MODEL)" "$(MUSE_GLIMMER_SAVED)-mlx.npz" build/glimmer-wide.npz build "$(MUSE_GLIMMER_DRAFT)"
	$(AFFINE_PYTHON) tests/muse_glimmer_oracle.py judge build/glimmer-wide-fp32.npz build/glimmer-wide.npz

# Step costs by row count and kernel, for the block times in src/muse_glimmer_draft.c.
build/muse_glimmer_step_bench: $$(filter-out $(OBJ)/src/muse_glimmer.o,$$(ENGINE_OBJECTS)) \
    $(OBJ)/tests/muse_glimmer_step_bench.o
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

.PHONY: muse-glimmer-compare-test
muse-glimmer-compare-test:
	$(PYTHON) tests/glimmer_compare_test.py
portable-test: muse-glimmer-compare-test
