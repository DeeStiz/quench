# What a hostile web page, client, folder or model output can do to
# quench-server (SECURITY.md). These need neither a model nor a Mac.
build/server_access_test: $(OBJ)/tests/server_access_test.o $(OBJ)/src/server_access.o
build/server_http_test: $(OBJ)/tests/server_http_test.o $(OBJ)/src/server_http.o $(OBJ)/src/server_access.o \
  $(OBJ)/src/server_connections.o $(OBJ)/src/http_body.o $(OBJ)/src/api_anthropic.o
build/server_paths_cli: $(OBJ)/tests/server_paths_cli.o $(OBJ)/src/server_paths.o
build/server_access_test build/server_http_test build/server_paths_cli: Makefile | build
	$(CC) $(LDFLAGS) $(filter %.o,$^) $(JSON_LIBS) -lm -pthread $(if $(filter Linux,$(shell uname -s)),-ldl) -o $@
build/planted_lane.dylib: tests/planted_lane.c Makefile | build
	$(CC) $(STRICT) $(LDFLAGS) -shared -fPIC $< -o $@

.PHONY: server-access-test server-http-test server-paths-test chat-utf8-test
server-access-test: build/server_access_test
	build/server_access_test
server-http-test: build/server_http_test
	build/server_http_test
server-paths-test: build/server_paths_cli build/planted_lane.dylib
	$(PYTHON) tests/server_paths_test.py build/server_paths_cli build/planted_lane.dylib
chat-utf8-test: build/chat_cli
	$(PYTHON) tests/chat_utf8_test.py build/chat_cli
portable-test: server-access-test server-http-test server-paths-test chat-utf8-test

# The same through the whole server, over a scripted engine
# (mk/server_queue.mk). It links Apple frameworks, so it stays on the Mac.
.PHONY: server-security-http-test
server-security-http-test: build/quench-server-stub build/planted_lane.dylib
	$(PYTHON) tests/server_security_http_test.py build/quench-server-stub build/planted_lane.dylib
