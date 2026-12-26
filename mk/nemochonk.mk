# Mistral 5 NemoChonk token engine (QD_ARCH_MISTRAL5, docs/nemochonk.md#engine):
# the adapter (src/nemochonk.c) over a converted checkpoint, the Metal-free
# forward graph builder the planner shares (src/nemochonk_graph.c) and the
# converted-checkpoint reader (src/mistral5_config.c). The kernels and their
# emitters come from mk/nemochonk_{residual,gdp,attn,moe}.mk.
ENGINE_SOURCES += src/mistral5_config.c src/nemochonk_graph.c src/nemochonk_prefix.c src/nemochonk_embedding.c src/nemochonk_experts.c src/expert_store.c src/nemochonk.c

build/nemochonk_embedding_test: $(OBJ)/tests/nemochonk_embedding_test.o $(OBJ)/src/nemochonk_embedding.o
	$(CC) $(LDFLAGS) $^ -o $@

.PHONY: nemochonk-embedding-test
nemochonk-embedding-test: build/nemochonk_embedding_test
	build/nemochonk_embedding_test
portable-test: nemochonk-embedding-test

build/nemochonk_prefix_test: $(OBJ)/tests/nemochonk_prefix_test.o $(OBJ)/src/nemochonk_prefix.o \
    $(OBJ)/src/nemochonk_gdp.o $(QWEN35_OPS)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: nemochonk-prefix-test
nemochonk-prefix-test: build/nemochonk_prefix_test
	build/nemochonk_prefix_test
portable-test: nemochonk-prefix-test

.PHONY: nemochonk-prefix-gpu-test
nemochonk-prefix-gpu-test: build/stream_cli build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(PYTHON) -I tests/nemochonk_prefix_test.py \
	    build/stream_cli "$(NEMOCHONK_MODEL)" build/stages.metallib

# Experts on the SSD (src/expert_store.c, docs/ssd-experts.md): the store without a
# model, and the engine at several memory sizes (GPU, exclusive window).
build/expert_store_test: $(OBJ)/tests/expert_store_test.o $(OBJ)/src/expert_store.o
	$(CC) $(LDFLAGS) $^ -lpthread -o $@

.PHONY: expert-store-test nemochonk-ssd-test nemochonk-drafts-test ssd-read-tool
expert-store-test: build/expert_store_test
	build/expert_store_test
portable-test: expert-store-test

nemochonk-ssd-test: build/stream_cli build/chat_cli build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(PYTHON) -I tests/nemochonk_ssd_test.py "$(NEMOCHONK_MODEL)"

nemochonk-drafts-test: build/stream_cli build/chat_cli build/tokenizer_cli build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(PYTHON) -I tests/nemochonk_drafts_test.py "$(NEMOCHONK_MODEL)"

# Apple's ways to read a file, timed (docs/experiments.md).
ssd-read-tool: build/ssd_read_bench
build/ssd_read_bench: tools/ssd_read_bench.m
	$(CC) -O2 -fobjc-arc -Wall -Wextra $< -framework Foundation -framework Metal -o $@
