# Dead-strip the GPU entry points from the two parser tests.
.PHONY: draft-config-test dspark-gguf-test
draft-config-test: build/dflash_config_test build/dspark_config_test
	build/dflash_config_test
	build/dspark_config_test

# A GGUF model's draft file (src/dspark_gguf.c), on synthetic ones.
dspark-gguf-test: build/dspark_gguf_test
	build/dspark_gguf_test

portable-test: draft-config-test dspark-gguf-test

DSPARK_FILE := $(OBJ)/src/dspark_gguf.o $(OBJ)/src/weight_read.o
build/dflash_config_test build/dspark_config_test: build/%: $(OBJ)/tests/%.o $(DSPARK_FILE) $(CHECKPOINT)
	$(CC) $(LDFLAGS) $(DEAD_STRIP_LDFLAGS) $^ $(JSON_LIBS) -lm -lpthread -o $@
build/dspark_gguf_test: $(OBJ)/tests/dspark_gguf_test.o $(OBJ)/src/dspark_check.o $(DSPARK_FILE) $(CHECKPOINT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -lpthread -o $@
