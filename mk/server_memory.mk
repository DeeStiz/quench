# Memory-pressure shedding of parked conversations (src/server_memory.c,
# src/park_shed.h; docs/server.md#memory-pressure).
build/quench-server: $(OBJ)/src/server_memory.o

.PHONY: park-shed-test server-memory-http-test
park-shed-test: build/park_shed_test
	build/park_shed_test
portable-test: park-shed-test

build/park_shed_test: $(OBJ)/tests/park_shed_test.o $(OBJ)/src/server_memory.o | build
	$(CC) $(LDFLAGS) $^ -o $@

# Signals simulate pressure through the real server over the scripted engine.
server-memory-http-test: build/quench-server-stub
	$(PYTHON) tests/server_memory_http_test.py build/quench-server-stub
