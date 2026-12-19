# Thin Anthropic Messages API (/v1/messages) translator (src/api_anthropic.c).
build/quench-server: $(OBJ)/src/api_anthropic.o

build/api_anthropic_test: $(OBJ)/tests/api_anthropic_test.o $(OBJ)/src/api_anthropic.o
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -o $@

.PHONY: api-anthropic-test
api-anthropic-test: build/api_anthropic_test
	build/api_anthropic_test

.PHONY: anthropic-http-test
anthropic-http-test: build/quench-server-stub
	$(PYTHON) tests/anthropic_http_test.py build/quench-server-stub
