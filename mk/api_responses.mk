# The OpenAI Responses API (/v1/responses) over the chat path (src/api_responses.c).
build/quench-server: $(OBJ)/src/api_responses.o

build/api_responses_test: $(OBJ)/tests/api_responses_test.o $(OBJ)/src/api_responses.o $(CHAT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: api-responses-test
api-responses-test: build/api_responses_test
	build/api_responses_test
portable-test: api-responses-test

.PHONY: responses-http-test
responses-http-test: build/quench-server-stub
	$(PYTHON) tests/responses_http_test.py build/quench-server-stub
