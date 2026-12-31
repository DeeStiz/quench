# Qwen4 adapter (PLE tables, shared-page parking, graph builder, decode loop, DFlash2).
ENGINE_SOURCES += src/q4_kv_store.c src/qwen4_ple.c src/qwen4_park.c src/engine.c src/decode_build.c src/decode_build_layers.c src/decode_build_draft.c src/decode_submit.c src/decode_loop.c src/decode_loop_speculate.c src/dflash.c src/dflash_check.c src/qwen4_config.c
STAGE_AIR += build/hc_short.air build/stages.air build/delta.air build/sparse.air build/ple.air build/forward_state.air build/mtp.air build/dflash.air build/qwen4_tile.air

# The graph builder on synthetic checkpoints of several layer counts, against
# a counting stand-in for the stage device (no GPU, no model).
build/qwen4_graph_test: $(OBJ)/tests/qwen4_graph_test.o $(OBJ)/src/decode_build.o $(OBJ)/src/decode_build_layers.o $(OBJ)/src/decode_build_draft.o $(OBJ)/src/decode_graph.o $(OBJ)/src/int8_direct.o $(OBJ)/src/gguf.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/qwen4_graph_test.o $(OBJ)/src/decode_build.o $(OBJ)/src/decode_build_layers.o $(OBJ)/src/decode_build_draft.o $(OBJ)/src/decode_graph.o $(OBJ)/src/int8_direct.o $(OBJ)/src/gguf.o -o $@

build/q4_kv_store_test: $(OBJ)/tests/q4_kv_store_test.o $(OBJ)/src/q4_kv_store.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

# Opt-in full-size file I/O. The synthetic test inspects the raw file layout.
build/q4_kv_scale_test: $(OBJ)/tests/q4_kv_scale_test.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: q4-kv-scale-test
q4-kv-scale-test: build/q4_kv_scale_test
	build/q4_kv_scale_test

.PHONY: q4-kv-store-test
q4-kv-store-test: build/q4_kv_store_test
	build/q4_kv_store_test

portable-test: q4-kv-store-test qwen4-graph-test qwen4-layout-test qwen4-tokenizer-json-test
.PHONY: qwen4-graph-test
qwen4-graph-test: build/qwen4_graph_test
	build/qwen4_graph_test

build/qwen4_layout_test: $(OBJ)/tests/qwen4_layout_test.o
	$(CC) $(LDFLAGS) $^ -o $@

.PHONY: qwen4-layout-test
qwen4-layout-test: build/qwen4_layout_test
	build/qwen4_layout_test

# GPU (exclusive window): the kernels for GGUF's n-gram rows.
.PHONY: ple-rows-gpu-test
ple-rows-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(AFFINE_PYTHON) -I tests/ple_rows_gpu_test.py

# A Qwen4 tokenizer.json splits and merges as tiktoken.model (synthetic files).
.PHONY: qwen4-tokenizer-json-test
qwen4-tokenizer-json-test: build/tokenizer_cli
	$(PYTHON) tests/qwen4_tokenizer_json_test.py build/tokenizer_cli
