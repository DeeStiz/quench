# Regenerate for the current interpreter even when the files have not changed.
.PHONY: engine-abi-test
engine-abi-test: | build
	$(PYTHON) tests/engine_abi_test.py > build/engine_abi_test.c
	$(CC) $(CPPFLAGS) $(STRICT) -Isrc -fsyntax-only build/engine_abi_test.c
# tools/profile_prefill.py and tests/profile_decode_test.py pass these
# ctypes structures to stage_device.dylib; keep the mirror in step.
portable-test: engine-abi-test

forward-test: engine-abi-test

build/plan_probe: $$(ENGINE_OBJECTS) $(OBJ)/tests/plan_probe.o $(OBJ)/src/provider_policy.o
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

build/engine_capacity_test: $$(ENGINE_OBJECTS) $(OBJ)/tests/engine_capacity_test.o
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

.PHONY: engine-capacity-test
engine-capacity-test: build/engine_capacity_test build/stages.metallib
	build/engine_capacity_test "$(MODEL)" build/stages.metallib

build/ple_tables_test: $$(ENGINE_OBJECTS) $(OBJ)/tests/ple_tables_test.o
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

.PHONY: ple-tables-test
ple-tables-test: build/ple_tables_test
	$(PYTHON) tests/ple_tables_test.py

forward-test: ple-tables-test

.PHONY: qwen4-config-test
qwen4-config-test: build/quench-generate build/stages.metallib
	$(PYTHON) tests/qwen4_config_test.py

forward-test: qwen4-config-test

.PHONY: profile-decode-test
profile-decode-test: engine-abi-test build/stage_device.dylib build/stages.metallib
	$(PYTHON) tests/profile_decode_test.py "$(MODEL)"
	$(if $(DFLASH),$(PYTHON) tests/profile_decode_test.py "$(MODEL)" --dflash "$(DFLASH)")
