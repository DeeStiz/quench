# Table-driven server policy per model provider (pure C23, CPU-testable).
build/quench-server: $(OBJ)/src/provider_policy.o

.PHONY: provider-policy-test
provider-policy-test: build/provider_policy_test
	./build/provider_policy_test

build/provider_policy_test: $(OBJ)/tests/provider_policy_test.o $(OBJ)/src/provider_policy.o
	$(CC) $(LDFLAGS) $^ -o $@
