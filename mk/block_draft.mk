# The DFlash2 drafts of LFM3 and Qwen3.8 27B: checks and graph (Metal-free),
# and loading and running one (src/block_draft_run.c).
ENGINE_SOURCES += src/block_draft.c src/block_draft_run.c src/affine_quantize.c

# Both need the GPU and Qwen3.8 27B with its draft: speed and equal replies,
# then reuse, parking, pauses and the end of the context.
QWEN38_MODEL ?= $(HOME)/models/Qwen3.8-27B-4bit
QWEN38_DRAFT ?= $(HOME)/models/Qwen3.8-27B-DFlash2
build/qwen35_draft_bench: $$(filter-out $(OBJ)/src/qwen35.o,$$(ENGINE_OBJECTS)) $(OBJ)/tests/qwen35_draft_bench.o
	$(CC) $(LDFLAGS) $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

.PHONY: qwen35-draft-test
qwen35-draft-test: build/qwen35_draft_bench build/stream_cli build/stages.metallib
	$(QWEN35_PYTHON) tests/qwen35_draft_test.py "$(QWEN38_MODEL)" "$(QWEN38_DRAFT)" build
