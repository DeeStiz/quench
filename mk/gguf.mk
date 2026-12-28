build/gguf_test: $(OBJ)/tests/gguf_test.o $(OBJ)/src/gguf.o
	$(CC) $(LDFLAGS) $^ -o $@

STAGE_AIR += build/ggml_experts.air

.PHONY: gguf-test
gguf-test: build/gguf_test
	build/gguf_test

GGUF_MODEL := $(CHECKPOINT) $(OBJ)/src/gguf_read.o $(OBJ)/src/affine_quantize.o $(OBJ)/src/weight_read.o $(OBJ)/src/qwen4_ple.o $(TOKENIZER)
build/gguf_model_test: $(OBJ)/tests/gguf_model_test.o $(GGUF_MODEL)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -lpthread -o $@

.PHONY: gguf-model-test
gguf-model-test: build/gguf_model_test
	build/gguf_model_test
portable-test: gguf-model-test

# GPU (exclusive window): the kernels for experts in ggml's packed blocks.
.PHONY: ggml-experts-gpu-test
ggml-experts-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(AFFINE_PYTHON) -I tests/ggml_experts_gpu_test.py
