# The decoder that plain language models share (docs/roadmap-models.md): config,
# graph, engine loop and its kernels.
ENGINE_SOURCES += src/decoder_config.c src/decoder_graph.c src/decoder.c
ENGINE_SOURCES += src/exl3_graph.c src/exl3_banks.c src/exl3_format.c src/exl3_bind.c
# Prefill, one-row steps and pausing, shared with src/lfm3.c.
ENGINE_SOURCES += src/row_engine.c
STAGE_AIR += build/decoder.air build/decoder_attention.air build/exl3.air
# Latent attention, mixture-of-experts layers and SSD expert paging, which know
# no model family.
ENGINE_SOURCES += src/latent_attention.c src/expert_layer.c src/moe_experts.c
STAGE_AIR += build/latent_attention.air build/expert_layer.air

build/moe_experts_test: $(OBJ)/tests/moe_experts_test.o $(OBJ)/src/moe_experts.o \
    $(OBJ)/src/expert_store.o $(CHECKPOINT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lpthread -o $@

.PHONY: moe-experts-test
moe-experts-test: build/moe_experts_test
	build/moe_experts_test
portable-test: moe-experts-test

build/decoder_config_test: $(OBJ)/tests/decoder_config_test.o $(OBJ)/src/decoder_config.o \
    $(OBJ)/src/affine_format.o $(OBJ)/src/decode_graph.o $(OBJ)/src/moe_experts.o \
    $(OBJ)/src/expert_store.o $(CHECKPOINT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -lpthread -o $@

.PHONY: decoder-config-test
decoder-config-test: build/decoder_config_test
	build/decoder_config_test

ifeq ($(shell uname -s),Darwin)
build/decoder_graph_test: LDFLAGS += -framework Foundation -framework Metal
endif
build/decoder_graph_test: $(OBJ)/tests/decoder_graph_test.o $(OBJ)/src/affine_quantize.o \
    $(filter-out $(OBJ)/src/check.o,$(PLAN)) $(CHECKPOINT) Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) $(JSON_LIBS) -lm -o $@

.PHONY: decoder-graph-test
decoder-graph-test: build/decoder_graph_test
	build/decoder_graph_test
portable-test: decoder-graph-test

.PHONY: decoder-chat-test
decoder-chat-test: build/chat_cli
	$(PYTHON) tests/decoder_chat_test.py build/chat_cli
portable-test: decoder-chat-test

# Latent attention and expert layers on tiny random models. The first goal makes
# them on the CPU with mlx-lm; the second needs a quench-build gpu window.
DECODER_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python
LATENT_EXPERTS_DIR ?= build/latent-experts
.PHONY: latent-experts-models latent-experts-gpu-test
latent-experts-models:
	$(DECODER_PYTHON) tests/latent_experts_gpu_test.py make $(LATENT_EXPERTS_DIR)
latent-experts-gpu-test: build/qwen35_cli build/stream_cli build/stages.metallib
	$(DECODER_PYTHON) tests/latent_experts_gpu_test.py run $(LATENT_EXPERTS_DIR) build/qwen35_cli build/stream_cli build/stages.metallib

.PHONY: decoder-attention-gpu-test
decoder-attention-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(DECODER_PYTHON) tests/decoder_attention_gpu_test.py

.PHONY: expert-route-gpu-test
expert-route-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(DECODER_PYTHON) tests/expert_route_gpu_test.py

.PHONY: qwen-experts-gpu-test gpt-oss-gpu-test
qwen-experts-gpu-test gpt-oss-gpu-test: build/qwen35_cli build/stream_cli build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(DECODER_PYTHON) tests/qwen_experts_gpu_test.py "$(MODEL)"

# Scalar EXL3 reference, also writes inputs for the packed Metal kernel test.
build/exl3_decode_test: $(OBJ)/tests/exl3_decode_test.o $(OBJ)/tests/exl3_decode.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: exl3-decode-test exl3-gpu-test exl3-model-test
exl3-decode-test: build/exl3_decode_test
	build/exl3_decode_test
portable-test: exl3-decode-test

exl3-gpu-test: build/exl3_decode_test build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(DECODER_PYTHON) tests/exl3_gpu_test.py

exl3-model-test: build/qwen35_cli build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(PYTHON) tests/exl3_model_test.py "$(MODEL)" build/qwen35_cli build/stages.metallib

build/exl3_banks_test: $(OBJ)/tests/exl3_banks_test.o $(OBJ)/src/qwen4_ple.o $(CHECKPOINT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: exl3-banks-test
exl3-banks-test: build/exl3_banks_test
	build/exl3_banks_test
portable-test: exl3-banks-test

# Experimental base checkpoint only. No server registration.
build/lastkv_cli: $$(ENGINE_OBJECTS) $(OBJ)/tests/lastkv_cli.o
	$(CC) $(LDFLAGS) $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@
