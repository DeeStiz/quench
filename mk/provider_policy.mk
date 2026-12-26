# Model family registry (src/model_family.c, linked through TOKENIZER and
# ENGINE_SOURCES), table-driven server policy per family and quench-generate's
# option resolution. Pure C23, CPU-testable.
build/quench-server: $(OBJ)/src/provider_policy.o
build/quench-generate build/block-probe build/quench-router build/quench-row-router build/quench-narrow build/quench-verify16 build/quench-width-router: $(OBJ)/src/provider_policy.o $(OBJ)/src/generate_options.o

.PHONY: provider-policy-test model-family-test generate-options-test
provider-policy-test: build/provider_policy_test
	build/provider_policy_test

model-family-test: build/model_family_test
	build/model_family_test

generate-options-test: build/generate_options_test
	build/generate_options_test

portable-test: model-family-test provider-policy-test generate-options-test

build/provider_policy_test: $(OBJ)/tests/provider_policy_test.o $(OBJ)/src/provider_policy.o $(OBJ)/src/model_family.o $(GGUF)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -o $@

# Links every layer that keys a table by family (chat, policy, registry) so a
# family missing a row fails here, without Metal.
build/model_family_test: $(OBJ)/tests/model_family_test.o $(OBJ)/src/provider_policy.o $(CHAT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

build/generate_options_test: $(OBJ)/tests/generate_options_test.o $(OBJ)/src/generate_options.o $(OBJ)/src/provider_policy.o $(OBJ)/src/model_family.o $(GGUF)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -o $@

.PHONY: optimization-policy-test
optimization-policy-test: build/optimization_policy_test
	build/optimization_policy_test

portable-test: optimization-policy-test

build/optimization_policy_test: $(OBJ)/tests/optimization_policy_test.o $(OBJ)/src/qwen4_config.o $(CHECKPOINT) $(OBJ)/src/hardware_common.o $(OBJ)/src/provider_policy.o $(OBJ)/src/model_family.o $(GGUF)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -o $@
