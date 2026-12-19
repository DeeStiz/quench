# Shared saved-graph LRU variant cache across token adapters.
ENGINE_SOURCES += src/graph_cache.c

.PHONY: graph-cache-test
graph-cache-test: build/graph_cache_test
	build/graph_cache_test

portable-test: graph-cache-test

build/graph_cache_test: $(OBJ)/tests/graph_cache_test.o $(OBJ)/src/graph_cache.o $(OBJ)/src/decode_graph.o
	$(CC) $(LDFLAGS) $^ -o $@
