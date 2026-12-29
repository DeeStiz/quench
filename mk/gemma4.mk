# Gemma 4 text tower (12B Unified, 26B-A4B MoE, 31B Dense, E2B, E4B).
# Modular split: gemma4_config (config + role binder), gemma4_ops (kernels of
# each matrix format), gemma4_moe (router + sparse SwitchGLU experts),
# gemma4_park (host-RAM KV parking), gemma4_table (E2B and E4B's per-layer
# inputs), gemma4 (text backbone + decode loop).
ENGINE_SOURCES += src/gemma4_config.c src/gemma4_ops.c src/gemma4_moe.c src/gemma4_park.c src/gemma4_table.c \
  src/gemma4.c
STAGE_AIR += build/gemma4.air build/gemma4_moe.air

GEMMA4_MODEL ?= $(HOME)/models/gemma-4-12B-it-4bit

# The config, the binder and the graph helpers, without Metal.
GEMMA4_PORTABLE := $(call qd_objects,src/gemma4_config.c src/gemma4_ops.c src/affine_format.c \
  src/layer_ops.c src/decode_graph.c src/expert_layer.c src/exl3_graph.c src/step_ops.c \
  src/scratch_pool.c)

build/gemma4_config_test build/gemma4_ops_test: build/%: $(OBJ)/tests/%.o $(GEMMA4_PORTABLE) $(OBJ)/src/gemma4_table.o $(CHECKPOINT) Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) $(JSON_LIBS) -lm -o $@

build/gemma4_park_test: $(OBJ)/tests/gemma4_park_test.o $(OBJ)/src/gemma4_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/gemma4_park_test.o $(OBJ)/src/gemma4_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o -o $@

.PHONY: gemma4-config-test gemma4-ops-test gemma4-park-test gemma4-chat-test
gemma4-config-test: build/gemma4_config_test
	./build/gemma4_config_test

gemma4-ops-test: build/gemma4_ops_test
	./build/gemma4_ops_test

gemma4-park-test: build/gemma4_park_test
	build/gemma4_park_test

portable-test: gemma4-config-test gemma4-ops-test gemma4-park-test

gemma4-chat-test: build/chat_cli build/tokenizer_cli
	$(PYTHON) tests/gemma4_chat_test.py "$(GEMMA4_MODEL)"

# GPU (exclusive window): every mix of widths, dispatched by src/gemma4_ops.c.
.PHONY: gemma4-kernels-gpu-test
gemma4-kernels-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(AFFINE_PYTHON) -I tests/gemma4_kernels_gpu_test.py --verbose
