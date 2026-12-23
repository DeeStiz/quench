# Thin Anthropic Messages API (/v1/messages) translator (src/api_anthropic.c).
build/quench-server: $(OBJ)/src/api_anthropic.o

build/api_anthropic_test: $(OBJ)/tests/api_anthropic_test.o $(OBJ)/src/api_anthropic.o
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -o $@

.PHONY: api-anthropic-test
api-anthropic-test: build/api_anthropic_test
	build/api_anthropic_test

# Where each chat format puts a system message that isn't the first message.
.PHONY: late-system-test
late-system-test: build/chat_cli
	$(PYTHON) tests/late_system_test.py build/chat_cli
portable-test: late-system-test

# The thinking options that the model lists report, against the prompts.
.PHONY: thinking-options-test
thinking-options-test: build/chat_cli
	$(PYTHON) tests/thinking_options_test.py build/chat_cli
portable-test: thinking-options-test

.PHONY: anthropic-http-test
anthropic-http-test: build/quench-server-stub
	$(PYTHON) tests/anthropic_http_test.py build/quench-server-stub
