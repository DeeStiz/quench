# Dead-strip the GPU entry points from the two parser tests.
.PHONY: draft-config-test
draft-config-test: build/dflash_config_test build/dspark_config_test
	build/dflash_config_test
	build/dspark_config_test

portable-test: draft-config-test

build/dflash_config_test build/dspark_config_test: build/%: $(OBJ)/tests/%.o $(CHECKPOINT)
	$(CC) $(LDFLAGS) $(DEAD_STRIP_LDFLAGS) $^ $(JSON_LIBS) -lm -o $@
