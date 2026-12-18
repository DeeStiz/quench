# Mistral 5 NemoChonk token engine (QD_ARCH_MISTRAL5, docs/nemochonk.md#engine):
# the adapter (src/nemochonk.c) over a converted checkpoint, the Metal-free
# forward graph builder the planner shares (src/nemochonk_graph.c) and the
# converted-checkpoint reader (src/mistral5_config.c). The kernels and their
# emitters come from mk/nemochonk_{residual,gdp,attn,moe}.mk.
ENGINE_SOURCES += src/mistral5_config.c src/nemochonk_graph.c src/nemochonk_prefix.c src/nemochonk_embedding.c src/nemochonk.c

build/nemochonk_embedding_test: $(OBJ)/tests/nemochonk_embedding_test.o $(OBJ)/src/nemochonk_embedding.o
	$(CC) $(LDFLAGS) $^ -o $@

.PHONY: nemochonk-embedding-test
nemochonk-embedding-test: build/nemochonk_embedding_test
	build/nemochonk_embedding_test
portable-test: nemochonk-embedding-test

build/nemochonk_prefix_test: $(OBJ)/tests/nemochonk_prefix_test.o $(OBJ)/src/nemochonk_prefix.o \
    $(OBJ)/src/nemochonk_gdp.o $(OBJ)/src/qwen35_ops.o $(OBJ)/src/decode_graph.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: nemochonk-prefix-test
nemochonk-prefix-test: build/nemochonk_prefix_test
	build/nemochonk_prefix_test
portable-test: nemochonk-prefix-test

.PHONY: nemochonk-prefix-gpu-test
nemochonk-prefix-gpu-test: build/stream_cli build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(PYTHON) -I tests/nemochonk_prefix_test.py \
	    build/stream_cli "$(NEMOCHONK_MODEL)" build/stages.metallib
