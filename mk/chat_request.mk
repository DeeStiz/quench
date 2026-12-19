# Validate requests before loading an adapter or invoking the engine.
build/quench-server: $(OBJ)/src/chat_request.o

portable-test: chat-request-test
.PHONY: chat-request-test
chat-request-test: build/chat_request_test
	$<

build/chat_request_test: $(OBJ)/tests/chat_request_test.o $(OBJ)/src/chat_request.o
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -o $@
