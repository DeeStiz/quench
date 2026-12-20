build/gguf_test: $(OBJ)/tests/gguf_test.o $(OBJ)/src/gguf.o
	$(CC) $(LDFLAGS) $^ -o $@

.PHONY: gguf-test
gguf-test: build/gguf_test
	build/gguf_test
