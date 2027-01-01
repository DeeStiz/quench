# Fair admission to the generation lane (src/server_queue.c). Its portable
# unit test is in the Makefile.
build/quench-server: $(OBJ)/src/server_queue.o

# quench-server over a scripted engine (tests/server_stub_engine.c), for HTTP
# tests that need neither a model nor the GPU: src/server_main.c compiled with
# its engine calls renamed, linked with everything build/quench-server links
# except server_main.o. A module that adds an object to build/quench-server
# adds it to SERVER_STUB_PARTS too (this link fails until it does).
SERVER_STUB_PARTS = $$(ENGINE_OBJECTS) $(CHAT) $$(DECISION) $$(VISION) \
  $(filter-out $(OBJ)/src/check.o,$(PLAN)) \
  $(addprefix $(OBJ)/src/,api_anthropic.o api_responses.o chat_request.o http_body.o provider_policy.o \
    server_lanes.o server_media.o server_media_http.o server_progress.o server_embed.o \
    server_http.o server_access.o server_connections.o server_paths.o \
    server_catalog_http.o server_cli.o server_options.o server_tool_context.o server_help.o \
    server_plan.o server_queue.o server_catalog.o server_codex.o server_codex_text.o server_memory.o server_record.o model_mark.o) $$(REPLY_FORM)

$(OBJ)/tests/server_main_stub.o: src/server_main.c tests/server_stub_engine.h Makefile VERSION | $(OBJ)/tests
	$(CC) $(CPPFLAGS) $(STRICT) $(JSON_CFLAGS) $(DEPFLAGS) -include tests/server_stub_engine.h -c $< -o $@

build/quench-server-stub: $(OBJ)/tests/server_main_stub.o $(OBJ)/tests/server_stub_engine.o $(SERVER_STUB_PARTS)
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -framework CoreFoundation \
	  -framework CoreGraphics -framework ImageIO -framework MetalPerformanceShaders \
	  -framework Accelerate -framework AVFoundation -framework CoreMedia -o $@

# Linux cannot link the server, but it can compile it: every server source above
# except server_media.c, which draws with CoreGraphics. An error that would stop
# the Mac build then fails `make portable-test`. Linux finds the two Mach headers
# server_main.c includes in tests/apple_headers; the Mac uses its own. A new
# server source also needs its line in mk/portable-files.
.PHONY: server-compile-test
server-compile-test: $(filter-out $(OBJ)/src/server_media.o,$(filter $(OBJ)/src/server_%.o,$(SERVER_STUB_PARTS))) \
  $(OBJ)/src/server_main.o $(OBJ)/tests/server_stub_engine.o
portable-test: server-compile-test
ifeq ($(shell uname -s),Linux)
$(OBJ)/src/server_main.o: CPPFLAGS += -Itests/apple_headers
endif

# The queue through the real HTTP path: service order across clients, health
# and status while a request runs, limits, a client that leaves, keep-alives.
.PHONY: server-queue-http-test
server-queue-http-test: build/quench-server-stub
	$(PYTHON) tests/server_queue_http_test.py build/quench-server-stub

# --save-conversations: off by default, its warning, and how the server stops.
.PHONY: save-conversations-http-test
save-conversations-http-test: build/quench-server-stub
	$(PYTHON) tests/save_conversations_http_test.py build/quench-server-stub

# Explicit reasoning limits with a scripted stream and no model.
.PHONY: reasoning-budget-http-test
reasoning-budget-http-test: build/quench-server-stub
	$(PYTHON) tests/reasoning_budget_http_test.py build/quench-server-stub

.PHONY: tool-context-http-test
tool-context-http-test: build/quench-server-stub
	$(PYTHON) tests/tool_context_http_test.py build/quench-server-stub

# Forms of reply the server cannot promise get a 400 that names the field.
.PHONY: reply-form-http-test
reply-form-http-test: build/quench-server-stub
	$(PYTHON) tests/reply_form_http_test.py build/quench-server-stub

.PHONY: server-catalog-test
server-catalog-test: build/quench-server-stub build/chat_cli
	$(PYTHON) tests/server_catalog_test.py build/quench-server-stub
