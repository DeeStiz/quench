CC = clang
PYTHON ?= python3.15
CPPFLAGS += -Iinclude
ifeq ($(shell uname -s),Linux)
CPPFLAGS += -D_DEFAULT_SOURCE
endif
CFLAGS += -std=c23 -Wall -Wextra -Wconversion -O2
JSON_CFLAGS = $(shell pkg-config --cflags jansson)
JSON_LIBS = $(shell pkg-config --libs jansson)

.PHONY: all test
all: build/quench build/quench-generate build/quench-server

build/quench: src/inspect.c src/checkpoint.c src/checkpoint.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(JSON_CFLAGS) src/inspect.c src/checkpoint.c $(LDFLAGS) $(JSON_LIBS) -o $@

build/stdbit_test: tests/stdbit_test.c include/stdbit.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) -o $@

build:
	mkdir -p $@

build/tokenizer_cli: tests/tokenizer_cli.c src/tokenizer.c src/tokenizer.h src/unicode_tables.h src/unicode_case.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(JSON_CFLAGS) tests/tokenizer_cli.c src/tokenizer.c $(LDFLAGS) $(JSON_LIBS) -o $@

build/chat_cli: tests/chat_cli.c src/chat.c src/chat.h src/tokenizer.c src/tokenizer.h src/unicode_tables.h src/unicode_case.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(JSON_CFLAGS) tests/chat_cli.c src/chat.c src/tokenizer.c $(LDFLAGS) $(JSON_LIBS) -o $@

# The C tokenizer against the checkpoint's tiktoken encoder (needs tiktoken).
.PHONY: tokenizer-test
tokenizer-test: build/tokenizer_cli
	$(PYTHON) tests/tokenizer_test.py $(MODEL) build/tokenizer_cli

# The selector test links the native drafter with Darwin dead stripping.
build/verify_width_test: tests/verify_width_test.c src/dflash.c src/dflash.h src/decode_graph.h src/engine.h src/verify_width.h | build
	$(CC) $(CFLAGS) $(JSON_CFLAGS) -Wl,-dead_strip $< $(JSON_LIBS) -o $@

.PHONY: verify-width-test
verify-width-test: build/verify_width_test
	build/verify_width_test

# Streamed requests with prefix reuse against a fresh engine (GPU).
.PHONY: reuse-test
reuse-test: build/stream_cli build/stages.metallib
	$(PYTHON) tests/prefix_reuse_test.py $(MODEL) build/stream_cli build/stages.metallib
	$(PYTHON) tests/prefix_reuse_test.py $(MODEL) build/stream_cli build/stages.metallib 256 6000
	$(PYTHON) tests/prefix_reuse_test.py $(MODEL) build/stream_cli build/stages.metallib 2048 14000

# Switching conversations restores parked state exactly (GPU).
.PHONY: park-test
.PHONY: sampling-test loop-test
sampling-test: build/stream_cli build/stages.metallib
	$(PYTHON) tests/sampling_test.py $(MODEL) build/stream_cli build/stages.metallib

build/loop_test: tests/loop_test.c src/chat.c src/chat.h src/tokenizer.c src/tokenizer.h src/unicode_tables.h src/unicode_case.h | build
	$(CC) -std=c23 -O2 -Wall -Wextra -Werror $(JSON_CFLAGS) tests/loop_test.c src/chat.c src/tokenizer.c $(JSON_LIBS) -o $@

loop-test: build/loop_test
	build/loop_test

park-test: build/stream_cli build/stages.metallib
	$(PYTHON) tests/park_test.py $(MODEL) build/stream_cli build/stages.metallib
	$(PYTHON) tests/park_test.py $(MODEL) build/stream_cli build/stages.metallib 256
	$(PYTHON) tests/park_test.py $(MODEL) build/stream_cli build/stages.metallib 2048 5
	$(PYTHON) tests/park_replay_test.py $(MODEL) build/stream_cli build/stages.metallib

# Graph scratch over a long served conversation (GPU).
.PHONY: scratch-test
scratch-test: build/stream_cli build/stages.metallib
	$(PYTHON) tests/scratch_growth_test.py $(MODEL) build/stream_cli build/stages.metallib 60000

# The C chat rendering and tool-call reading against the checkpoint's Python.
.PHONY: chat-test
chat-test: build/chat_cli
	$(PYTHON) tests/chat_test.py $(MODEL) build/chat_cli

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

STAGE_AIR = build/hc_short.air build/stages.air build/packed.air build/delta.air build/sparse.air build/staged.air build/dense_attention.air build/weight_touch.air build/ple.air build/vocabulary.air build/forward_state.air build/mtp.air build/dflash.air build/kv_attention.air build/quant_decode.air build/dspark.air build/inkling2.air build/nemotron_h.air
.PHONY: stage-probe stage-test
stage-probe: build/stage_device.dylib build/stages.metallib

ENGINE_SOURCES := src/stage_device.m src/decode_graph.c src/decode_build.c src/decode_loop.c src/dflash.c src/dspark.c src/checkpoint.c src/checkpoint_bind.c src/adapter.c src/engine.c src/inkling2.c src/nemotron_h.c src/nemotron_h_config.c
ENGINE_HEADERS := src/verify_width.h src/checkpoint.h src/decode_graph.h src/dflash.h src/dspark.h src/engine.h src/adapter.h src/inkling2.h src/nemotron_h.h

build/stage_device.dylib: $(ENGINE_SOURCES) $(ENGINE_HEADERS) | build
	$(CC) -std=c23 -O2 -Wall -Wextra -Werror -dynamiclib -fobjc-arc $(JSON_CFLAGS) -framework Foundation -framework Metal $(ENGINE_SOURCES) $(JSON_LIBS) -o $@

build/stream_cli: $(ENGINE_SOURCES) tests/stream_cli.c $(ENGINE_HEADERS) | build
	$(CC) -std=c23 -O2 -Wall -Wextra -Werror -fobjc-arc $(JSON_CFLAGS) -framework Foundation -framework Metal $(ENGINE_SOURCES) tests/stream_cli.c $(JSON_LIBS) -o $@

# The OpenAI-compatible chat server.
build/quench-server: $(ENGINE_SOURCES) src/server_main.c src/chat.c src/chat.h src/tokenizer.c src/tokenizer.h src/unicode_tables.h src/unicode_case.h $(ENGINE_HEADERS) | build
	$(CC) -std=c23 -O2 -Wall -Wextra -Werror -fobjc-arc $(JSON_CFLAGS) -framework Foundation -framework Metal $(ENGINE_SOURCES) src/server_main.c src/chat.c src/tokenizer.c $(JSON_LIBS) -o $@

# One greedy request from token IDs, without Python.
build/quench-generate: $(ENGINE_SOURCES) src/generate_main.c $(ENGINE_HEADERS) | build
	$(CC) -std=c23 -O2 -Wall -Wextra -Werror -fobjc-arc $(JSON_CFLAGS) -framework Foundation -framework Metal $(ENGINE_SOURCES) src/generate_main.c $(JSON_LIBS) -o $@

# Match the safe floating-point ordering and fast elementary functions used by
# the pinned short hyper-connection kernels.
build/hc_short.air: STAGE_MATH = -fmetal-math-mode=safe -fmetal-math-fp32-functions=fast
STAGE_MATH = -fno-fast-math -ffp-contract=off
$(STAGE_AIR): build/%.air: src/%.metal | build
	$(METALC) -isysroot "$(MACOS_SDK)" -std=metal4.0 $(STAGE_MATH) -mmacosx-version-min=26.2 -fmodules-cache-path=build/module-cache -c $< -o $@

build/stages.air build/delta.air build/sparse.air build/staged.air build/ple.air build/dense_attention.air: src/bf16_gate.h
build/sparse.air build/dense_attention.air build/kv_attention.air build/quant_decode.air build/dspark.air build/inkling2.air: src/nvfp4.h
build/weight_touch.air: src/weight_touch.h
build/stages.air build/vocabulary.air build/ple.air build/quant_decode.air build/dspark.air build/inkling2.air build/nemotron_h.air: src/file_affine.h

# Nemotron-H config and every tensor role against the safetensors headers
# (CPU only: no Metal, no tensor payloads). MODEL defaults to the pinned pack.
NEMOTRON_H_MODEL ?= $(HOME)/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit
build/nemotron_h_manifest_cli: tests/nemotron_h_manifest_cli.c src/nemotron_h_config.c src/nemotron_h.h src/checkpoint.c src/checkpoint.h | build
	$(CC) -std=c23 -O2 -Wall -Wextra -Werror $(CPPFLAGS) $(JSON_CFLAGS) tests/nemotron_h_manifest_cli.c src/nemotron_h_config.c src/checkpoint.c $(JSON_LIBS) -o $@

.PHONY: nemotron-h-manifest
nemotron-h-manifest: build/nemotron_h_manifest_cli
	build/nemotron_h_manifest_cli "$(NEMOTRON_H_MODEL)"

.PHONY: nemotron-h-chat-test
nemotron-h-chat-test: build/tokenizer_cli build/chat_cli
	$(PYTHON) tests/nemotron_h_chat_test.py "$(NEMOTRON_H_MODEL)"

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
