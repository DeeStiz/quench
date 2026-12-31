# Prompt projections on 8-bit inputs (docs/int8-prefill.md) and the tools that
# judge their quality.
ENGINE_SOURCES += src/int8_prefill.c src/int8_direct.c
STAGE_AIR += build/int8_prefill.air build/int8_direct.air build/hyper_int8.air build/delta_blocks.air

build/int8_prefill_test: $(OBJ)/tests/int8_prefill_test.o $(OBJ)/src/int8_prefill.o \
    $(OBJ)/src/hardware_common.o $(OBJ)/src/decode_graph.o Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) -lm -o $@

# GPU (exclusive window): the kernels against scalar code on synthetic data.
build/int8_prefill_gpu_test: $(OBJ)/tests/int8_prefill_gpu_test.o $(OBJ)/src/int8_prefill.o \
    $(OBJ)/src/affine_format.o $(OBJ)/src/decode_graph.o $(OBJ)/src/stage_device.o $(STAGE_HARDWARE)
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

build/int8_direct_gpu_test: $(OBJ)/tests/int8_direct_gpu_test.o $(OBJ)/src/int8_direct.o \
    $(OBJ)/src/decode_graph.o $(OBJ)/src/stage_device.o $(STAGE_HARDWARE)
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

.PHONY: int8-prefill-gpu-test int8-direct-gpu-test int8-prefill-engine-test
int8-direct-gpu-test: build/int8_direct_gpu_test build/stages.metallib
	sh tests/qwen35_gpu_guard.sh build/int8_direct_gpu_test build/stages.metallib

# The release also ships a Metal 4.1 library, which another compiler mode builds.
metal41-test: metal41-int8-test
.PHONY: metal41-int8-test
metal41-int8-test: build/int8_direct_gpu_test build/metal41/stages.metallib
	sh tests/qwen35_gpu_guard.sh build/int8_direct_gpu_test build/metal41/stages.metallib

int8-prefill-gpu-test: build/int8_prefill_gpu_test build/stages.metallib
	sh tests/qwen35_gpu_guard.sh build/int8_prefill_gpu_test build/stages.metallib

# GPU, with a Muse Glimmer checkpoint: every fallback, forced, and what the
# generator, the server's log and /v1/models say about it.
int8-prefill-engine-test: build/quench-generate build/quench-server build/tokenizer_cli \
    build/stages.metallib
	$(PYTHON) tests/int8_prefill_engine_test.py "$(MUSE_GLIMMER_MODEL)"

.PHONY: int8-prefill-test logit-score-test bench-prefill-test
int8-prefill-test: build/int8_prefill_test
	./build/int8_prefill_test
logit-score-test:
	$(PYTHON) tests/logit_score_test.py
bench-prefill-test:
	$(PYTHON) tests/bench_prefill_test.py
portable-test: int8-prefill-test logit-score-test bench-prefill-test
