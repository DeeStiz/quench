# Qwen3.5 live conversation reuse, prompt marks and host-RAM parking
# (src/qwen35_park.c, no Metal), with its CPU store test.
ENGINE_SOURCES += src/qwen35_park.c

build/qwen35_park_test: $(OBJ)/tests/qwen35_park_test.o $(OBJ)/src/qwen35_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/qwen35_park_test.o $(OBJ)/src/qwen35_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o -o $@

.PHONY: qwen35-park-test
qwen35-park-test: build/qwen35_park_test
	build/qwen35_park_test

portable-test: qwen35-park-test
