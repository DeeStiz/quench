# Optional macOS arm64 LiteRT-LM backend. Kept out of the default build.
LITERT_DIR = build/litert
LITERT_LM = $(LITERT_DIR)/CLiteRTLM_mac.xcframework/macos-arm64_x86_64
$(OBJ)/src/embed.o: CPPFLAGS += -I$(LITERT_LM)/Headers -DLITERT_LM_APPLE_COREAI_ENABLED
$(OBJ)/src/embed.o: mk/embed.mk $(LITERT_LM)/Headers/CLiteRTLM/embedding_engine.h

build/quench_embed_lane.dylib: $(OBJ)/src/embed.o $(LITERT_LM)/libCLiteRTLM_mac.dylib
	$(CC) $(LDFLAGS) -dynamiclib $^ -Wl,-rpath,@loader_path/litert/CLiteRTLM_mac.xcframework/macos-arm64_x86_64 -o $@

build/quench-server: $(OBJ)/src/server_embed.o

build/quench_embed_stub.dylib: $(OBJ)/tests/embed_stub.o
	$(CC) $(LDFLAGS) -dynamiclib $^ -o $@

# The same fixture exporting the image lane kind: the server must disable it.
$(OBJ)/tests/embed_stub_bad_abi.o: tests/embed_stub.c mk/embed.mk | $(OBJ)/tests
	$(CC) $(CPPFLAGS) $(STRICT) $(JSON_CFLAGS) -DEMBED_STUB_KIND=QD_LANE_PLUGIN_IMAGE -c $< -o $@

build/quench_embed_stub_bad_abi.dylib: $(OBJ)/tests/embed_stub_bad_abi.o
	$(CC) $(LDFLAGS) -dynamiclib $^ -o $@

.PHONY: server-embedding-test
server-embedding-test: build/quench-server-stub build/quench_embed_stub.dylib build/quench_embed_stub_bad_abi.dylib
	$(PYTHON) tests/server_embed_test.py build/quench-server-stub build/quench_embed_stub.dylib build/quench_embed_stub_bad_abi.dylib

EMBEDDING_MODEL ?= $(HOME)/models/embeddinggemma-2-740m-litert-lm/embeddinggemma-2-740m_coreai.litertlm
.PHONY: server-embedding-gpu-test
server-embedding-gpu-test: build/quench-server-stub build/quench_embed_lane.dylib
	sh tests/qwen35_gpu_guard.sh $(PYTHON) tests/server_embed_gpu_test.py build/quench-server-stub "$(EMBEDDING_MODEL)"
