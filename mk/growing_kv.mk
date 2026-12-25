# Key-value caches that grow with the conversation (Muse Glimmer, Qwen4).
ENGINE_SOURCES += src/growing_kv.c

build/growing_kv_test: $(OBJ)/tests/growing_kv_test.o $(OBJ)/src/growing_kv.o
	$(CC) $(LDFLAGS) $^ -o $@

.PHONY: growing-kv-test
growing-kv-test: build/growing_kv_test
	$<
portable-test: growing-kv-test
