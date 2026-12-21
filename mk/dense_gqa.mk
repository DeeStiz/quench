build/dense_gqa_config_test: $(OBJ)/tests/dense_gqa_config_test.o $(OBJ)/src/dense_gqa_config.o
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: dense-gqa-config-test
dense-gqa-config-test: build/dense_gqa_config_test
	build/dense_gqa_config_test
