# Inkling-2-Loop adapter (config, host-RAM parking, Metal 4 backbone & DSpark).
ENGINE_SOURCES += src/inkling2_config.c src/inkling2_park.c src/inkling2_graph.c src/inkling2.c src/dspark.c src/dspark_check.c
STAGE_AIR += build/inkling2.air build/dspark.air

build/inkling2_config_test: $(OBJ)/tests/inkling2_config_test.o $(OBJ)/src/inkling2_config.o $(GGUF) Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/inkling2_config_test.o $(OBJ)/src/inkling2_config.o $(GGUF) $(JSON_LIBS) -o $@

build/inkling2_park_test: $(OBJ)/tests/inkling2_park_test.o $(OBJ)/src/inkling2_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/inkling2_park_test.o $(OBJ)/src/inkling2_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o -o $@

# The graph of a step, for MLX checkpoints and GGUF files.
build/inkling2_graph_test: $(call qd_objects,tests/inkling2_graph_test.c src/inkling2_graph.c src/target_sampling.c src/target_order.c src/logit_sampler.c \
    src/score_groups.c \
    src/expert_layer.c src/exl3_graph.c src/layer_ops.c src/step_ops.c src/affine_format.c src/decode_graph.c \
    src/scratch_pool.c) $(CHECKPOINT) Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) $(JSON_LIBS) -lm -o $@

.PHONY: inkling2-config-test inkling2-graph-test inkling2-park-test
inkling2-graph-test: build/inkling2_graph_test
	build/inkling2_graph_test

inkling2-config-test: build/inkling2_config_test
	./build/inkling2_config_test

inkling2-park-test: build/inkling2_park_test
	build/inkling2_park_test

portable-test: inkling2-config-test inkling2-graph-test inkling2-park-test

# Logits and greedy IDs against mlx-vlm on the real checkpoint. The 32-bit
# reference takes minutes on the CPU. The test needs an exclusive GPU window.
INKLING2_MODEL ?= $(HOME)/models/lmstudio-community/Inkling-2-Mini-MLX-4bit
INKLING2_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python
INKLING2_ORACLE ?= build/inkling2-oracle
.PHONY: inkling2-float32 inkling2-oracle-test
inkling2-float32:
	$(INKLING2_PYTHON) tests/inkling2_oracle.py float32 "$(INKLING2_MODEL)" "$(INKLING2_ORACLE)"
	$(INKLING2_PYTHON) tests/inkling2_oracle.py float32-nvfp4 "$(INKLING2_MODEL)" "$(INKLING2_ORACLE)"

inkling2-oracle-test: build/qwen35_cli build/stages.metallib
	$(INKLING2_PYTHON) tests/inkling2_oracle.py mlx "$(INKLING2_MODEL)" "$(INKLING2_ORACLE)"
	$(INKLING2_PYTHON) tests/inkling2_oracle.py quench "$(INKLING2_MODEL)" "$(INKLING2_ORACLE)" build/qwen35_cli build/stages.metallib
	$(INKLING2_PYTHON) tests/inkling2_oracle.py judge "$(INKLING2_ORACLE)"
