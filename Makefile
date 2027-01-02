PYTHON ?= python3.15

# Opt in per machine. Route the complete request once, even with multiple goals.
# The inner Make and unconfigured hosts use the ordinary dependency graph.
ifneq ($(and $(wildcard $(HOME)/.config/build-router/quench),$(if $(QUENCH_ROUTED),,yes)),)
requested := $(or $(MAKECMDGOALS),all)
export QUENCH_GOALS := $(requested)
export MODEL
.PHONY: $(requested) route-quench
$(requested): route-quench
# A worker's copy lacks most of the repository and the private denylist, and
# Linux can't show what macOS keeps in its file cache, so these are checked here first.
route-quench:
	$(if $(filter portable-test,$(requested)),@$(PYTHON) tests/docs_link_test.py)
	$(if $(filter portable-test,$(requested)),@$(PYTHON) tests/repo_hygiene_test.py)
	$(if $(filter portable-test,$(requested)),@$(PYTHON) tests/manifest_lint_test.py)
	$(if $(filter portable-test,$(requested)),@$(PYTHON) tests/file_cache_lint_test.py)
	$(if $(filter portable-test,$(requested)),@quench-build make weight-read-test park-store-test)
	@quench-build make
else

.DELETE_ON_ERROR:
CC = clang
QUENCH_VERSION ?= $(or $(strip $(shell cat VERSION 2>/dev/null)),0.0.0-dev)
# The commit, with -dirty when a tracked file has changed since. Read once per run.
ifeq ($(origin QUENCH_GIT_SHA),undefined)
QUENCH_GIT_SHA := $(strip $(shell git describe --always --dirty --abbrev=12 --exclude='*' 2>/dev/null))
endif
CPPFLAGS += -Iinclude -DQUENCH_VERSION=\"$(QUENCH_VERSION)\"
ifneq ($(QUENCH_GIT_SHA),)
CPPFLAGS += -DQUENCH_GIT_SHA=\"$(QUENCH_GIT_SHA)\"
endif
ifeq ($(shell uname -s),Linux)
CPPFLAGS += -D_DEFAULT_SOURCE
DARWIN_MIN_FLAGS =
DEAD_STRIP_CFLAGS = -ffunction-sections -fdata-sections
DEAD_STRIP_LDFLAGS = -Wl,--gc-sections
else
MACOS_MIN ?= 26.2
DARWIN_MIN_FLAGS = -mmacosx-version-min=$(MACOS_MIN)
DEAD_STRIP_CFLAGS =
DEAD_STRIP_LDFLAGS = -Wl,-dead_strip
LDFLAGS += $(DARWIN_MIN_FLAGS)
endif
CFLAGS += -std=c23 -Wall -Wextra -Wconversion -O2 $(DARWIN_MIN_FLAGS) $(DEAD_STRIP_CFLAGS)
JSON_CFLAGS = $(shell pkg-config --cflags jansson)
JSON_LIBS = $(shell pkg-config --libs jansson)

.PHONY: all test
all: build/quench build/quench-generate build/quench-server

# The server, generator, native test harnesses and dylib share translation
# units. Keep the inspector and the CLI tools usable without Apple frameworks.
DEPFLAGS = -MMD -MP -MF $@.d -MT $@
OBJ := build/obj
# GGUF models: the format, the families that have a table and nothing of Metal.
GGUF_SOURCES := src/gguf.c src/ggml_unpack.c src/gguf_model.c src/gguf_muse_glimmer.c src/gguf_qwen3.c src/gguf_qwen35.c src/gguf_qwen4.c src/gguf_nemochonk.c src/gguf_nemotron_h.c src/gguf_gemma4.c src/gguf_inkling2.c
GGUF := $(addprefix $(OBJ)/,$(addsuffix .o,$(basename $(GGUF_SOURCES))))
TOKENIZER_SOURCES := src/model_family.c src/model_dirs.c src/tokenizer.c src/tokenizer_hf.c src/tokenizer_tekken.c $(GGUF_SOURCES)
TOKENIZER := $(addprefix $(OBJ)/,$(addsuffix .o,$(basename $(TOKENIZER_SOURCES))))
CHAT_SOURCES := src/chat.c src/chat_budget.c src/chat_qwen4.c src/chat_inkling2.c src/chat_nemotron_h.c src/chat_qwen35.c src/chat_gemma4.c src/chat_mistral5.c src/chat_muse_glimmer.c src/chat_lfm3.c src/chat_decoder.c src/chat_late_system.c src/chat_thinking.c \
  src/chat_template.c src/jinja_parse.c src/jinja_value.c src/jinja_render.c src/jinja_builtins.c
CHAT := $(addprefix $(OBJ)/,$(addsuffix .o,$(basename $(CHAT_SOURCES)))) $(TOKENIZER)
CHECKPOINT := $(OBJ)/src/checkpoint.o $(OBJ)/src/exl3_format.o $(OBJ)/src/exl3_banks.o $(GGUF)
# The op helpers of src/layer_ops.h, which other families use too.
QWEN35_OPS := $(addprefix $(OBJ)/src/,layer_ops.o exl3_graph.o affine_format.o decode_graph.o)
# build/quench check: the memory planner (pure C) and a hardware probe that
# uses Metal on macOS and the OS elsewhere (docs/memory-planning.md).
PLAN_SOURCES := src/park_store.c src/check.c src/model_plan.c src/plan_qwen4.c src/plan_inkling2.c \
  src/plan_nemotron_h.c src/plan_qwen35.c src/plan_gemma4.c src/hardware_common.c \
  src/provider_policy.c src/model_family.c src/model_dirs.c $(GGUF_SOURCES) \
  src/nemotron_h_config.c src/qwen35_config.c src/inkling2_config.c src/gemma4_config.c src/gemma4_ops.c src/gemma4_step.c src/gemma4_table.c src/gemma4_draft.c \
  src/dflash_check.c src/qwen4_ple.c src/qwen4_config.c src/dspark_check.c src/dspark_gguf.c src/bind_layout.c src/weight_read.c \
  src/scratch_pool.c src/decode_graph.c src/int8_direct.c src/decode_build.c src/decode_build_layers.c src/decode_build_draft.c src/nemotron_h_graph.c src/layer_ops.c \
  src/qwen35_forward.c src/step_ops.c src/inkling2_graph.c src/qwen3_tts_config.c \
  src/mistral5_config.c src/plan_mistral5.c src/nemochonk_mtp_plan.c src/nemochonk_vision_file.c src/inkling2_vision_file.c src/gemma_mmproj.c src/nemochonk_graph.c src/nemochonk_residual.c \
  src/nemochonk_experts.c src/expert_store.c \
  src/nemochonk_gdp.c src/nemochonk_attn.c src/nemochonk_moe.c \
  src/affine_format.c \
  src/muse_glimmer_config.c src/muse_glimmer_graph.c src/muse_glimmer_draft.c src/plan_muse_glimmer.c \
  src/lfm3_config.c src/lfm3_graph.c src/block_draft.c src/plan_block_draft.c src/plan_lfm3.c src/int8_prefill.c \
  src/qwen4_exp_graph.c src/plan_qwen4_exp.c \
  src/microscaled.c src/dory2_config.c src/dory2_weights.c src/dory2_graph.c src/plan_dory2.c \
  src/exl3_graph.c src/decoder_config.c src/decoder_graph.c src/latent_attention.c src/expert_layer.c src/moe_experts.c src/plan_decoder.c
PLAN := $(addprefix $(OBJ)/,$(addsuffix .o,$(basename $(PLAN_SOURCES))))
ifeq ($(shell uname -s),Darwin)
PLAN += $(OBJ)/src/hardware_apple.o
build/quench: LDFLAGS += -framework Foundation -framework Metal -framework IOKit
else
PLAN += $(OBJ)/src/hardware_portable.o
endif
APPLE_LIBS := -framework Foundation -framework Metal -framework IOKit
STRICT = $(filter-out -Wconversion,$(CFLAGS)) -Werror

build $(OBJ)/src $(OBJ)/tests:
	mkdir -p $@

$(OBJ)/src/%.o: src/%.c Makefile | $(OBJ)/src
	$(CC) $(CPPFLAGS) $(STRICT) $(JSON_CFLAGS) $(DEPFLAGS) -c $< -o $@

$(OBJ)/src/stage_device.o: src/stage_device.m Makefile | $(OBJ)/src
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(JSON_CFLAGS) $(DEPFLAGS) -c $< -o $@

$(OBJ)/tests/%.o: tests/%.c Makefile | $(OBJ)/tests
	$(CC) $(CPPFLAGS) $(STRICT) $(JSON_CFLAGS) $(DEPFLAGS) -c $< -o $@

$(OBJ)/tests/stdbit_test.o $(OBJ)/src/inspect.o: STRICT = $(CFLAGS)
# A new version or commit rebuilds only the objects that name it.
VERSION_OBJECTS := $(addprefix $(OBJ)/src/,inspect.o bench.o replay.o server_cli.o server_record.o stage_device.o generate_main.o server_main.o tune_main.o decision_main.o optimization_probe.o tune_device.o) $(OBJ)/tests/tune_profile_test.o
VERSION_STAMP := $(OBJ)/version-$(QUENCH_VERSION)-$(QUENCH_GIT_SHA)
$(VERSION_OBJECTS): $(VERSION_STAMP)
$(VERSION_STAMP): | $(OBJ)/src
	rm -f $(OBJ)/version-*
	touch $@

build/quench: $(OBJ)/src/inspect.o $(OBJ)/src/cli.o $(CHECKPOINT) $(PLAN)
build/tokenizer_cli: $(OBJ)/tests/tokenizer_cli.o $(TOKENIZER)
build/chat_cli: $(OBJ)/tests/chat_cli.o $(CHAT)
build/loop_test: $(OBJ)/tests/loop_test.o $(CHAT)
build/nemotron_h_manifest_cli: $(OBJ)/tests/nemotron_h_manifest_cli.o $(OBJ)/src/nemotron_h_config.o $(OBJ)/src/affine_format.o $(OBJ)/src/decode_graph.o $(CHECKPOINT)
build/quench build/tokenizer_cli build/chat_cli build/loop_test build/nemotron_h_manifest_cli:
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

build/stdbit_test: $(OBJ)/tests/stdbit_test.o
	$(CC) $(LDFLAGS) $^ -o $@

# The weight binder's span layout, which the planner shares (no GPU).
build/bind_layout_test: $(OBJ)/tests/bind_layout_test.o $(OBJ)/src/bind_layout.o
	$(CC) $(LDFLAGS) $^ -o $@

.PHONY: bind-layout-test
bind-layout-test: build/bind_layout_test
	build/bind_layout_test

# Copied weights must not stay in the file cache as well.
build/weight_read_test: $(OBJ)/tests/weight_read_test.o $(OBJ)/src/weight_read.o
	$(CC) $(LDFLAGS) $^ -lpthread -o $@

.PHONY: weight-read-test file-cache-lint-test
weight-read-test: build/weight_read_test
	build/weight_read_test
file-cache-lint-test:
	$(PYTHON) tests/file_cache_lint_test.py

.PHONY: portable-test accuracy-test reasoning-bench-test lean-bench-test manifest-lint-test repo-hygiene-test docs-tables-test docs-link-test
portable-test: test file-cache-lint-test loop-test accuracy-test reasoning-bench-test lean-bench-test verify-width-test manifest-lint-test repo-hygiene-test docs-tables-test gguf-test decoder-config-test
ifneq ($(wildcard docs/README.md),)
portable-test: docs-link-test
endif
accuracy-test:
	$(PYTHON) tests/check_accuracy_test.py

manifest-lint-test:
	$(PYTHON) tests/manifest_lint_test.py

repo-hygiene-test:
	$(PYTHON) tests/repo_hygiene_test.py

docs-tables-test:
	$(PYTHON) tests/docs_tables_test.py

docs-link-test:
	$(PYTHON) tests/docs_link_test.py

# Graders, prompt generation and compare mode of tools/reasoning_bench.py (no server).
reasoning-bench-test:
	$(PYTHON) tests/reasoning_bench_test.py
	$(PYTHON) tests/repair_tasks_test.py
	$(PYTHON) tests/repair_workloads_test.py
	$(PYTHON) tests/repair_bench_test.py
	$(PYTHON) tests/repair_compare_test.py
	$(PYTHON) tests/calibrate_coding_test.py

# Offline fixtures. The real proof checker and inference run separately.
lean-bench-test:
	$(PYTHON) tests/lean_corpus_test.py
	$(PYTHON) tests/lean_check_test.py
	$(PYTHON) tests/lean_bench_test.py
	$(PYTHON) tests/lean_compare_test.py
	$(PYTHON) tests/lean_grade_test.py

# The C tokenizer against the checkpoint's tiktoken encoder (needs tiktoken).
.PHONY: tokenizer-test
tokenizer-test: build/tokenizer_cli
	$(PYTHON) tests/tokenizer_test.py $(MODEL) build/tokenizer_cli

# The GPU capability verdicts (mk/model_plan.mk runs it).
build/hardware_test: $(OBJ)/tests/hardware_test.o $(OBJ)/src/hardware_common.o
	$(CC) $(LDFLAGS) $^ -o $@

# quench-server's memory admission (src/server_plan.c): the decision on its
# own, and the plan for a model as the server would open it (CLI for
# tests/server_plan_test.py). mk/server_plan.mk links it into the server.
SERVER_PLAN := $(OBJ)/src/server_plan.o $(filter-out $(OBJ)/src/check.o,$(PLAN)) $(CHECKPOINT)
ifeq ($(shell uname -s),Darwin)
build/server_plan_test build/server_plan_cli: LDFLAGS += -framework Foundation -framework Metal -framework IOKit
else
build/server_plan_cli: LDFLAGS += -pthread
endif
build/server_plan_test: $(OBJ)/tests/server_plan_test.o $(SERVER_PLAN)
build/server_plan_cli: $(OBJ)/tests/server_plan_cli.o $(SERVER_PLAN)
build/server_plan_test build/server_plan_cli:
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

# quench-server's fair queue for the generation lane (src/server_queue.c):
# the scheduler on an injected clock and its blocking gate under threads. No
# engine. mk/server_queue.mk links it into the server.
ifneq ($(shell uname -s),Darwin)
build/server_queue_test: LDFLAGS += -pthread
endif
build/server_queue_test: $(OBJ)/tests/server_queue_test.o $(OBJ)/src/server_queue.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: server-queue-test
server-queue-test: build/server_queue_test
	build/server_queue_test

# The graph scratch pool the adapters share, on a counting backend.
build/scratch_pool_test: $(OBJ)/tests/scratch_pool_test.o $(OBJ)/src/scratch_pool.o
	$(CC) $(LDFLAGS) $^ -o $@

.PHONY: scratch-pool-test
scratch-pool-test: build/scratch_pool_test
	build/scratch_pool_test

# The adapters' graph builders, which quench check runs for scratch, against
# the bytes their engines reported.
GRAPH_SCRATCH := $(addprefix $(OBJ)/src/,scratch_pool.o decode_graph.o \
  nemotron_h_graph.o nemotron_h_config.o qwen35_forward.o expert_layer.o moe_experts.o expert_store.o exl3_graph.o layer_ops.o step_ops.o qwen35_config.o \
  block_draft.o muse_glimmer_graph.o int8_prefill.o hardware_common.o affine_format.o inkling2_graph.o inkling2_config.o) $(CHECKPOINT)
build/graph_scratch_test: $(OBJ)/tests/graph_scratch_test.o $(GRAPH_SCRATCH)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -lpthread -o $@

.PHONY: graph-scratch-test
graph-scratch-test: build/graph_scratch_test
	build/graph_scratch_test

# The Qwen4 config check over a matrix of configurations (no GPU, no model).
build/qwen4_dims_test: $(OBJ)/tests/qwen4_dims_test.o $(OBJ)/src/qwen4_config.o $(GGUF)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -o $@


.PHONY: qwen4-dims-test
qwen4-dims-test: build/qwen4_dims_test
	build/qwen4_dims_test

# The selector test links the native drafter with dead stripping.
build/verify_width_test: $(OBJ)/tests/verify_width_test.o
	$(CC) $(LDFLAGS) $(DEAD_STRIP_LDFLAGS) $< $(JSON_LIBS) -lm -o $@

.PHONY: verify-width-test
verify-width-test: build/verify_width_test
	build/verify_width_test

# Streamed requests with prefix reuse against a fresh engine (GPU).
.PHONY: reuse-test
reuse-test: build/stream_cli build/stages.metallib
	$(PYTHON) tests/prefix_reuse_test.py $(MODEL) build/stream_cli build/stages.metallib
	$(PYTHON) tests/prefix_reuse_test.py $(MODEL) build/stream_cli build/stages.metallib 256 6000
	$(PYTHON) tests/prefix_reuse_test.py $(MODEL) build/stream_cli build/stages.metallib 2048 14000
	$(PYTHON) tests/qwen4_reset_test.py $(MODEL) build/stream_cli build/stages.metallib

# Switching conversations restores parked state exactly (GPU).
.PHONY: park-test
.PHONY: sampling-test loop-test
sampling-test: build/stream_cli build/stages.metallib
	$(PYTHON) tests/sampling_test.py $(MODEL) build/stream_cli build/stages.metallib

loop-test: build/loop_test
	build/loop_test

park-test: build/stream_cli build/stages.metallib
	$(PYTHON) tests/shared_parking_test.py $(MODEL) build/stream_cli build/stages.metallib
	$(PYTHON) tests/park_test.py $(MODEL) build/stream_cli build/stages.metallib
	$(PYTHON) tests/park_test.py $(MODEL) build/stream_cli build/stages.metallib 256
	$(PYTHON) tests/park_test.py $(MODEL) build/stream_cli build/stages.metallib 2048 5
	$(PYTHON) tests/park_replay_test.py $(MODEL) build/stream_cli build/stages.metallib

# Graph scratch of Nemotron-H, Qwen3.5 and Inkling-2 over requests of many
# lengths on one engine, against the plan and against new engines (GPU).
.PHONY: pool-scratch-test
pool-scratch-test: build/stream_cli build/stages.metallib build/quench
	$(PYTHON) tests/pool_scratch_test.py $(MODEL) build/stream_cli build/stages.metallib build/quench

# Graph scratch over a long served conversation (GPU).
.PHONY: scratch-test
scratch-test: build/stream_cli build/stages.metallib
	$(PYTHON) tests/scratch_growth_test.py $(MODEL) build/stream_cli build/stages.metallib 60000

# The C chat rendering and tool-call reading against the checkpoint's Python.
.PHONY: chat-test
chat-test: build/chat_cli
	$(PYTHON) tests/chat_test.py $(MODEL) build/chat_cli

test: build/quench build/stdbit_test build/hardware_test build/bind_layout_test build/weight_read_test build/scratch_pool_test build/server_plan_test build/server_plan_cli \
    build/graph_scratch_test build/qwen4_dims_test build/server_queue_test build/qwen3_tts_config_test \
    build/mistral5_config_test build/api_anthropic_test build/park_store_test
	build/stdbit_test
	build/bind_layout_test
	build/weight_read_test
	build/hardware_test
	build/scratch_pool_test
	build/graph_scratch_test
	build/server_plan_test
	build/server_queue_test
	build/api_anthropic_test
	build/park_store_test
	build/qwen4_dims_test
	build/qwen3_tts_config_test build/qwen3_tts_fixture
	build/quench check build/qwen3_tts_fixture --memory-gib 16 > /dev/null
	build/mistral5_config_test build/mistral5_fixture
	build/quench check build/mistral5_fixture --memory-gib 48 > /dev/null
	$(PYTHON) tests/inspect_test.py build/quench
	$(PYTHON) tests/model_plan_test.py build/quench
	$(PYTHON) tests/server_plan_test.py build/server_plan_cli
	$(PYTHON) tests/tool_timing_test.py

# Without -sdk: with it, xcrun can pick Xcode's placeholder, which reports a missing Metal
# Toolchain even when that is installed. Override METALC to use another compiler.
METALC ?= xcrun metal
MACOS_SDK = $(shell xcrun -sdk macosx --show-sdk-path)
# Links shaders for macOS $(1). Without a version the linker marks the library as
# needing this Mac's own macOS, and an older one may refuse to load it.
link_shaders = $(METALC) -isysroot "$(MACOS_SDK)" -mmacosx-version-min=$(1) -o $@

.PHONY: router-probe
router-probe: build/router_gate build/router.metallib

build/router_gate: src/router_gate.m | build
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror $(DARWIN_MIN_FLAGS) -fobjc-arc -framework Foundation -framework Metal $< -o $@

build/router.air: src/router.metal Makefile | build
	$(METALC) -isysroot "$(MACOS_SDK)" -std=metal4.0 -mmacosx-version-min=$(MACOS_MIN) -fmodules-cache-path=build/module-cache $(DEPFLAGS) -c $< -o $@

build/router.metallib: build/router.air
	$(call link_shaders,$(MACOS_MIN)) $<

STAGE_AIR = build/packed.air build/staged.air build/dense_attention.air build/weight_touch.air build/vocabulary.air build/kv_attention.air build/quant_decode.air
.PHONY: stage-probe stage-test
stage-probe: build/stage_device.dylib build/stages.metallib

# The stage device takes its go/no-go from the hardware capability layer
# (src/hardware_common.c), so every link with stage_device.o needs both.
STAGE_HARDWARE := $(OBJ)/src/hardware_common.o $(OBJ)/src/hardware_apple.o $(OBJ)/src/weight_read.o
ENGINE_SOURCES := src/stage_device.m src/hardware_common.c src/hardware_apple.m src/decode_graph.c src/checkpoint.c src/checkpoint_bind.c src/gguf_read.c $(GGUF_SOURCES) src/weight_read.c src/bind_layout.c src/model_family.c src/model_dirs.c src/adapter.c src/scratch_pool.c
# Module fragments (mk/<module>.mk) append to ENGINE_SOURCES and STAGE_AIR
# and add their own targets, so new models and components do not edit the
# shared rules. Included before ENGINE_OBJECTS expands ENGINE_SOURCES. A
# fragment's link rules name objects with qd_objects and refer to variables
# that are complete only after every fragment is read (ENGINE_OBJECTS, other
# fragments' objects) as $$(NAME), which second expansion resolves.
qd_objects = $(addprefix $(OBJ)/,$(addsuffix .o,$(basename $(1))))
.SECONDEXPANSION:
-include $(sort $(wildcard mk/*.mk))
ENGINE_OBJECTS := $(addprefix $(OBJ)/,$(addsuffix .o,$(basename $(ENGINE_SOURCES))))

build/stage_device.dylib: $(ENGINE_OBJECTS)
	$(CC) $(LDFLAGS) -dynamiclib -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

build/stream_cli: $(ENGINE_OBJECTS) $(OBJ)/tests/stream_cli.o
build/quench-server: $(ENGINE_OBJECTS) $(OBJ)/src/server_main.o $(CHAT)
build/quench-generate: $(ENGINE_OBJECTS) $(OBJ)/src/generate_main.o
build/stream_cli build/quench-server build/quench-generate:
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

# Match the safe floating-point ordering and fast elementary functions used by
# the pinned short hyper-connection kernels.
build/hc_short.air build/metal41/hc_short.air: STAGE_MATH = -fmetal-math-mode=safe -fmetal-math-fp32-functions=fast
STAGE_MATH = -fno-fast-math -ffp-contract=off
compile_stage = $(METALC) -isysroot "$(MACOS_SDK)" -std=$(1) $(STAGE_MATH) -mmacosx-version-min=$(2) -fmodules-cache-path=build/module-cache $(DEPFLAGS) -c $< -o $@
$(STAGE_AIR): build/%.air: src/%.metal Makefile | build
	$(call compile_stage,metal4.0,$(MACOS_MIN))

# Include only files produced by a previous successful compilation.
-include $(wildcard $(OBJ)/src/*.o.d $(OBJ)/tests/*.o.d build/*.air.d)

build/stages.metallib: $(STAGE_AIR)
	$(call link_shaders,$(MACOS_MIN)) $^

# The library must load on the oldest macOS Quench supports, not only here.
.PHONY: shader-version-test
shader-version-test: build/stages.metallib
	$(PYTHON) tests/shader_version_test.py $(MACOS_MIN) $<

stage-test: stage-probe shader-version-test
stage-test: TEST_METALLIB = build/stages.metallib
stage-test metal41-test:
	$(PYTHON) tests/stage_test.py --metallib $(TEST_METALLIB)
	$(PYTHON) tests/hc_fusion_test.py --metallib $(TEST_METALLIB)
	$(PYTHON) tests/draft_shortlist_test.py --metallib $(TEST_METALLIB)
	$(PYTHON) tests/verify_rows_test.py --metallib $(TEST_METALLIB)

.PHONY: forward-test
forward-test: stage-test
	$(PYTHON) tests/weights_test.py
	$(PYTHON) tests/forward_binding_test.py
	$(PYTHON) tests/vocabulary_test.py
	$(PYTHON) tests/mtp_test.py
	$(PYTHON) tests/native_graph_test.py build/stage_device.dylib

build/command_times.dylib: tools/command_times.m | build
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror $(DARWIN_MIN_FLAGS) -fobjc-arc -dynamiclib -framework Foundation -framework Metal $< -o $@

endif
