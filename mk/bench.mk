# quench bench (src/bench.c, docs/commands.md): objects linked into build/quench
# and a check against a stub generator, with no model or GPU.
BENCH_OBJECTS := $(OBJ)/src/bench.o $(OBJ)/src/park_store.o $(CHAT)
ifeq ($(shell uname -s),Darwin)
BENCH_OBJECTS += $(OBJ)/src/bench_host_apple.o
build/quench: LDFLAGS += -framework IOKit
$(OBJ)/src/bench_host_apple.o: src/bench_host_apple.m Makefile | $(OBJ)/src
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(DEPFLAGS) -c $< -o $@
else
BENCH_OBJECTS += $(OBJ)/src/bench_host_portable.o
endif
build/quench: $(BENCH_OBJECTS)

.PHONY: bench-test
portable-test: bench-test
bench-test: build/quench
	$(PYTHON) tests/bench_test.py build/quench
