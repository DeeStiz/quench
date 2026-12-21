build/dense_gqa_config_test: $(OBJ)/tests/dense_gqa_config_test.o $(OBJ)/src/dense_gqa_config.o
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

build/dense_gqa_graph_test: $(OBJ)/tests/dense_gqa_graph_test.o $(OBJ)/src/dense_gqa_graph.o $(OBJ)/src/scratch_pool.o
	$(CC) $(LDFLAGS) $^ -o $@

.PHONY: dense-gqa-config-test dense-gqa-graph-test
dense-gqa-config-test: build/dense_gqa_config_test
	build/dense_gqa_config_test

dense-gqa-graph-test: build/dense_gqa_graph_test
	build/dense_gqa_graph_test
