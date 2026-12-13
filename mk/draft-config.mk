# Dead-strip the GPU entry points from the two parser tests.
.PHONY: draft-config-test
draft-config-test: build/dflash_config_test build/dspark_config_test
	build/dflash_config_test
	build/dspark_config_test

build/dflash_config_test build/dspark_config_test: build/%: $(OBJ)/tests/%.o $(CHECKPOINT)
	$(CC) $(LDFLAGS) -Wl,-dead_strip $^ $(JSON_LIBS) -o $@
