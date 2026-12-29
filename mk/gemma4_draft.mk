# Gemma 4's draft model (docs/google-models.md#draft-model): its files, graph and
# policy without Metal, then loading and running one.
ENGINE_SOURCES += src/gemma4_draft.c src/gemma4_draft_run.c
STAGE_AIR += build/gemma4_draft.air

build/gemma4_draft_test: $$(call qd_objects,tests/gemma4_draft_test.c src/gemma4_draft.c \
    src/gemma4_config.c src/gemma4_table.c src/gemma4_ops.c src/gemma4_step.c src/step_ops.c \
    src/expert_layer.c src/scratch_pool.c) $(QWEN35_OPS) $(CHECKPOINT) Makefile | build
	$(CC) $(LDFLAGS) $(sort $(filter-out Makefile,$^)) $(JSON_LIBS) -lm -o $@

.PHONY: gemma4-draft-test gemma4-draft-gpu-test
gemma4-draft-test: build/gemma4_draft_test
	./build/gemma4_draft_test

portable-test: gemma4-draft-test

# GPU (exclusive window): speed, equal replies, conversation state and a real
# server. GEMMA4_DRAFT_ITEMS lists what to run (tests/gemma4_draft_test.py).
GEMMA4_DRAFT_WORK ?= build/gemma4-draft
build/gemma4_draft_bench: $$(filter-out $(OBJ)/src/gemma4.o $(OBJ)/src/gemma4_draft_run.o,$$(ENGINE_OBJECTS)) $(OBJ)/tests/gemma4_draft_bench.o
	$(CC) $(LDFLAGS) $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@
gemma4-draft-gpu-test: build/gemma4_draft_bench build/stream_cli build/quench-server build/quench-generate build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(AFFINE_PYTHON) tests/gemma4_draft_test.py build $(GEMMA4_DRAFT_WORK) $(GEMMA4_DRAFT_ITEMS)
