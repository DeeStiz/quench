# Multi-lane GPU memory budget and concurrency coordinator for quench-server.
build/quench-server: $(OBJ)/src/server_lanes.o

build/server_lanes_test: $(OBJ)/tests/server_lanes_test.o $(OBJ)/src/server_lanes.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/server_lanes_test.o $(OBJ)/src/server_lanes.o -o $@

.PHONY: server-lanes-test
server-lanes-test: build/server_lanes_test
	./build/server_lanes_test
