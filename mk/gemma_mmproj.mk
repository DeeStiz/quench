# The image projector beside a Gemma 4 GGUF model, on sparse files. No model or GPU.
build/gemma_mmproj_test: $(OBJ)/tests/gemma_mmproj_test.o $(OBJ)/src/gemma_mmproj.o \
    $(OBJ)/src/gguf.o $(OBJ)/src/weight_read.o
	$(CC) $(LDFLAGS) $^ -lm -lpthread -o $@

.PHONY: gemma-mmproj-test
gemma-mmproj-test: build/gemma_mmproj_test
	$(PYTHON) tests/gemma_mmproj_test.py $<
portable-test: gemma-mmproj-test
