# Formats and kernels of MLX affine matrices, shared by model families
# (src/affine_format.h). stages.metal, ple.metal and staged.metal hold the rest
# of the kernels.
ENGINE_SOURCES += src/affine_format.c src/affine_load.c
STAGE_AIR += build/affine_rows.air
# One matrix on the CPU, for programs that do not link the engine.
AFFINE_LOAD := $(OBJ)/src/affine_load.o $(OBJ)/src/weight_read.o $(OBJ)/src/affine_format.o $(OBJ)/src/decode_graph.o

build/affine_format_test: $(OBJ)/tests/affine_format_test.o $(AFFINE_LOAD) $(CHECKPOINT) Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) $(JSON_LIBS) -lm -o $@

.PHONY: affine-format-test
affine-format-test: build/affine_format_test
	./build/affine_format_test
portable-test: affine-format-test

# Offline fitting only. Keep these flags out of the inference path.
AFFINE_FIT_FLAGS = $(CFLAGS) -Werror -O3 -ffp-contract=off -fno-math-errno -pthread
build/affine_fit.dylib: tools/affine_fit.c mk/affine.mk | build
	$(CC) $(CPPFLAGS) $(AFFINE_FIT_FLAGS) -dynamiclib $< $(LDFLAGS) -pthread -o $@

build/affine_fit_test: tests/affine_fit_test.c tools/affine_fit.c mk/affine.mk | build
	$(CC) $(CPPFLAGS) $(AFFINE_FIT_FLAGS) $< $(LDFLAGS) -pthread -lm -o $@

.PHONY: affine-fit-test
affine-fit-test: build/affine_fit_test
	$<
portable-test: affine-fit-test

# GPU (exclusive window): every kernel against exact products.
AFFINE_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python
.PHONY: affine-kernels-gpu-test
affine-kernels-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(AFFINE_PYTHON) -I tests/affine_kernels_gpu_test.py --verbose

# The capture tool includes the adapter to stop before a specific projection.
$(OBJ)/tests/kernel_replay.o: tools/kernel_replay.c Makefile | $(OBJ)/tests
	$(CC) $(CPPFLAGS) $(STRICT) $(JSON_CFLAGS) $(DEPFLAGS) -c $< -o $@

build/kernel-replay: $$(filter-out $(OBJ)/src/muse_glimmer.o,$$(ENGINE_OBJECTS)) \
    $(OBJ)/tests/kernel_replay.o
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@
