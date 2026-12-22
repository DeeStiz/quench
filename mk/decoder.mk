build/decoder_config_test: $(OBJ)/tests/decoder_config_test.o $(OBJ)/src/decoder_config.o
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: decoder-config-test
decoder-config-test: build/decoder_config_test
	build/decoder_config_test
