# Prompt projections on 8-bit inputs (docs/int8-prefill.md) and the tools that
# judge their quality.
ENGINE_SOURCES += src/int8_prefill.c
STAGE_AIR += build/int8_prefill.air

build/int8_prefill_test: $(OBJ)/tests/int8_prefill_test.o $(OBJ)/src/int8_prefill.o \
    $(OBJ)/src/hardware_common.o $(OBJ)/src/decode_graph.o Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) -lm -o $@

# GPU (exclusive window): the kernels against scalar code on synthetic data.
build/int8_prefill_gpu_test: $(OBJ)/tests/int8_prefill_gpu_test.o $(OBJ)/src/int8_prefill.o \
    $(OBJ)/src/decode_graph.o $(OBJ)/src/stage_device.o $(STAGE_HARDWARE)
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) -o $@

.PHONY: int8-prefill-gpu-test
int8-prefill-gpu-test: build/int8_prefill_gpu_test build/stages.metallib
	sh tests/qwen35_gpu_guard.sh build/int8_prefill_gpu_test build/stages.metallib

.PHONY: int8-prefill-test logit-score-test bench-prefill-test
int8-prefill-test: build/int8_prefill_test
	./build/int8_prefill_test
logit-score-test:
	$(PYTHON) tests/logit_score_test.py
bench-prefill-test:
	$(PYTHON) tests/bench_prefill_test.py
portable-test: int8-prefill-test logit-score-test bench-prefill-test
