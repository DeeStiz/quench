# Regenerate for the current interpreter even when the files have not changed.
.PHONY: engine-abi-test
engine-abi-test: | build
	$(PYTHON) tests/engine_abi_test.py > build/engine_abi_test.c
	$(CC) $(CPPFLAGS) $(STRICT) -Isrc -fsyntax-only build/engine_abi_test.c

forward-test: engine-abi-test

build/engine_capacity_test: $$(ENGINE_OBJECTS) $(OBJ)/tests/engine_capacity_test.o
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

.PHONY: engine-capacity-test
engine-capacity-test: build/engine_capacity_test build/stages.metallib
	build/engine_capacity_test "$(MODEL)" build/stages.metallib
