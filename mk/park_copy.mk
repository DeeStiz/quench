# Shared host <-> device parking copies (chunked dispatch_apply on Apple
# platforms, serial elsewhere) used by the Qwen4, Inkling-2 and Gemma 4 parkers.
ENGINE_SOURCES += src/park_copy.c

build/park_copy_test: $(OBJ)/tests/park_copy_test.o $(OBJ)/src/park_copy.o
	$(CC) $(LDFLAGS) $^ -o $@

# Serial versus chunked copies at parking sizes (multi-threaded, CPU only).
build/park_copy_bench: $(OBJ)/tests/park_copy_bench.o $(OBJ)/src/park_copy.o
	$(CC) $(LDFLAGS) $^ -o $@

.PHONY: park-copy-test park-copy-benchmark
park-copy-test: build/park_copy_test
	build/park_copy_test

park-copy-benchmark: build/park_copy_bench
	build/park_copy_bench

portable-test: park-copy-test
