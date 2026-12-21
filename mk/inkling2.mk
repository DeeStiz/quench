# Inkling-2-Loop adapter (config, host-RAM parking, Metal 4 backbone & DSpark).
ENGINE_SOURCES += src/inkling2_config.c src/inkling2_park.c src/inkling2_graph.c src/inkling2.c src/dspark.c src/dspark_check.c
STAGE_AIR += build/inkling2.air build/dspark.air

build/inkling2_config_test: $(OBJ)/tests/inkling2_config_test.o $(OBJ)/src/inkling2_config.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/inkling2_config_test.o $(OBJ)/src/inkling2_config.o $(JSON_LIBS) -o $@

build/inkling2_park_test: $(OBJ)/tests/inkling2_park_test.o $(OBJ)/src/inkling2_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/inkling2_park_test.o $(OBJ)/src/inkling2_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o -o $@

.PHONY: inkling2-config-test inkling2-park-test
inkling2-config-test: build/inkling2_config_test
	./build/inkling2_config_test

inkling2-park-test: build/inkling2_park_test
	build/inkling2_park_test

portable-test: inkling2-config-test inkling2-park-test
