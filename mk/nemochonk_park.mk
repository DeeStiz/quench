# Host-RAM parking for the converted Mistral 5 NemoChonk engine
# (src/nemochonk_park.c, no Metal) over its live prefix, with a CPU store test.
ENGINE_SOURCES += src/nemochonk_park.c

build/nemochonk_park_test: $(OBJ)/tests/nemochonk_park_test.o $(OBJ)/src/nemochonk_park.o \
    $(OBJ)/src/nemochonk_prefix.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o $(OBJ)/src/nemochonk_gdp.o \
    $(OBJ)/src/qwen35_ops.o $(OBJ)/src/decode_graph.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: nemochonk-park-test
nemochonk-park-test: build/nemochonk_park_test
	build/nemochonk_park_test
portable-test: nemochonk-park-test
