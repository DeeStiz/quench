CC = clang
PYTHON ?= python3.15
CPPFLAGS += -Iinclude
CFLAGS += -std=c23 -Wall -Wextra -Wconversion -O2
JSON_CFLAGS = $(shell pkg-config --cflags jansson)
JSON_LIBS = $(shell pkg-config --libs jansson)

.PHONY: all test
all: build/quench build/quench-generate

build/quench: src/inspect.c src/checkpoint.c src/checkpoint.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(JSON_CFLAGS) src/inspect.c src/checkpoint.c $(LDFLAGS) $(JSON_LIBS) -o $@

build/stdbit_test: tests/stdbit_test.c include/stdbit.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) -o $@

build:
	mkdir -p $@

test: build/quench build/stdbit_test
	build/stdbit_test
	$(PYTHON) tests/inspect_test.py build/quench
	$(PYTHON) tests/tool_timing_test.py

# Override METALC when the optional Metal component is mounted outside xcrun's path.
METALC ?= xcrun -sdk macosx metal
MACOS_SDK = $(shell xcrun -sdk macosx --show-sdk-path)

.PHONY: router-probe
router-probe: build/router_gate build/router.metallib

build/router_gate: src/router_gate.m | build
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal $< -o $@

build/router.air: src/router.metal | build
	$(METALC) -isysroot "$(MACOS_SDK)" -std=metal4.0 -mmacosx-version-min=26.2 -fmodules-cache-path=build/module-cache -c $< -o $@

build/router.metallib: build/router.air
	$(METALC) -isysroot "$(MACOS_SDK)" -o $@ $<

STAGE_AIR = build/hc_short.air build/stages.air build/packed.air build/delta.air build/sparse.air build/staged.air build/dense_attention.air build/weight_touch.air build/ple.air build/vocabulary.air build/forward_state.air build/mtp.air
.PHONY: stage-probe stage-test
stage-probe: build/stage_device.dylib build/stages.metallib

build/stage_device.dylib: src/stage_device.m src/decode_graph.c src/decode_build.c src/decode_loop.c src/checkpoint.c src/checkpoint_bind.c src/engine.c src/checkpoint.h src/decode_graph.h src/engine.h | build
	$(CC) -std=c23 -O2 -Wall -Wextra -Werror -dynamiclib -fobjc-arc $(JSON_CFLAGS) -framework Foundation -framework Metal src/stage_device.m src/decode_graph.c src/decode_build.c src/decode_loop.c src/checkpoint.c src/checkpoint_bind.c src/engine.c $(JSON_LIBS) -o $@

ENGINE_SOURCES := src/stage_device.m src/decode_graph.c src/decode_build.c src/decode_loop.c src/checkpoint.c src/checkpoint_bind.c src/engine.c

# One greedy request from token IDs, without Python.
build/quench-generate: $(ENGINE_SOURCES) src/generate_main.c src/checkpoint.h src/decode_graph.h src/engine.h | build
	$(CC) -std=c23 -O2 -Wall -Wextra -Werror -fobjc-arc $(JSON_CFLAGS) -framework Foundation -framework Metal $(ENGINE_SOURCES) src/generate_main.c $(JSON_LIBS) -o $@

# Match the safe floating-point ordering and fast elementary functions used by
# the pinned short hyper-connection kernels.
build/hc_short.air: STAGE_MATH = -fmetal-math-mode=safe -fmetal-math-fp32-functions=fast
STAGE_MATH = -fno-fast-math -ffp-contract=off
$(STAGE_AIR): build/%.air: src/%.metal | build
	$(METALC) -isysroot "$(MACOS_SDK)" -std=metal4.0 $(STAGE_MATH) -mmacosx-version-min=26.2 -fmodules-cache-path=build/module-cache -c $< -o $@

build/stages.air build/delta.air build/sparse.air build/staged.air build/ple.air build/dense_attention.air: src/bf16_gate.h
build/weight_touch.air: src/weight_touch.h
build/stages.air build/vocabulary.air build/ple.air: src/file_affine.h

build/stages.metallib: $(STAGE_AIR)
	$(METALC) -isysroot "$(MACOS_SDK)" -o $@ $^

stage-test: stage-probe
	$(PYTHON) tests/stage_test.py
	$(PYTHON) tests/hc_fusion_test.py
	$(PYTHON) tests/verify_rows_test.py

.PHONY: forward-test
forward-test: stage-test
	$(PYTHON) tests/weights_test.py
	$(PYTHON) tests/forward_binding_test.py
	$(PYTHON) tests/vocabulary_test.py
	$(PYTHON) tests/mtp_test.py
	$(PYTHON) tests/native_graph_test.py build/stage_device.dylib

build/command_times.dylib: tools/command_times.m | build
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fobjc-arc -dynamiclib -framework Foundation -framework Metal $< -o $@
