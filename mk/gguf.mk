build/gguf_test: $(OBJ)/tests/gguf_test.o $(OBJ)/src/gguf.o
	$(CC) $(LDFLAGS) $^ -o $@

.PHONY: gguf-test
gguf-test: build/gguf_test
	build/gguf_test

GGUF_MODEL := $(CHECKPOINT) $(OBJ)/src/gguf_read.o $(OBJ)/src/affine_quantize.o $(OBJ)/src/weight_read.o $(OBJ)/src/qwen4_ple.o $(TOKENIZER)
build/gguf_model_test: $(OBJ)/tests/gguf_model_test.o $(GGUF_MODEL)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: gguf-model-test
gguf-model-test: build/gguf_model_test
	build/gguf_model_test
portable-test: gguf-model-test
