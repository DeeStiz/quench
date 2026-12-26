.PHONY: block-path-test
portable-test: block-path-test
block-path-test:
	$(PYTHON) tests/block_path_test.py

.PHONY: forward-trace-test
forward-trace-test:
	$(PYTHON) tests/check_forward_test.py

forward-test: forward-trace-test

# Wide verification against single-row arithmetic (exclusive GPU window).
.PHONY: qwen4-wide-verify-test
qwen4-wide-verify-test: build/qwen4_trace.dylib build/stages.metallib
	$(AFFINE_PYTHON) -I tests/qwen4_wide_verify_test.py "$(MODEL)" "$(CASES)" build/qwen4-wide

# Instrumented native forward passes, only for tools/native_trace.py.
build/qwen4_trace.dylib: $(OBJ)/tests/trace_graph.o $(OBJ)/tests/trace_qwen4.o \
                         $$(filter-out $$(OBJ)/src/decode_build_layers.o $$(OBJ)/src/engine.o,$$(ENGINE_OBJECTS))
	$(CC) $(LDFLAGS) -dynamiclib -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

# Per-offset greedy probes. No hooks in the installed generator or server.
build/block-probe: $(OBJ)/tests/block_probe.o $(OBJ)/src/generate_main.o \
                   $$(filter-out $$(OBJ)/src/decode_loop_speculate.o,$$(ENGINE_OBJECTS))
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

build/quench-narrow: $(OBJ)/tests/narrow_graph.o $(OBJ)/src/generate_main.o \
                     $$(filter-out $$(OBJ)/src/decode_build_layers.o,$$(ENGINE_OBJECTS))
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

build/quench-verify16: $(OBJ)/tests/verify16.o $(OBJ)/tests/verify16_graph.o $(OBJ)/src/generate_main.o \
                       $$(filter-out $$(OBJ)/src/decode_loop_speculate.o $$(OBJ)/src/decode_build_layers.o,$$(ENGINE_OBJECTS))
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

build/quench-width-router: $(OBJ)/tests/width_router.o $(OBJ)/src/generate_main.o \
                           $$(filter-out $$(OBJ)/src/decode_loop_speculate.o,$$(ENGINE_OBJECTS))
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

build/quench-row-router: $(OBJ)/tests/row_router.o $(OBJ)/src/generate_main.o \
                         $$(filter-out $$(OBJ)/src/decode_loop_speculate.o,$$(ENGINE_OBJECTS))
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

# Only the experimental fixed-token binary loads both Qwen4 draft heads.
build/quench-router: $(OBJ)/tests/router_engine.o $(OBJ)/tests/router_decode.o $(OBJ)/tests/router_loop.o $(OBJ)/src/generate_main.o \
                     $$(filter-out $$(OBJ)/src/engine.o $$(OBJ)/src/decode_loop.o $$(OBJ)/src/decode_loop_speculate.o,$$(ENGINE_OBJECTS))
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

.PHONY: draft-router-test
portable-test: draft-router-test
draft-router-test: build/draft_router_test build/width_router_test
	./build/width_router_test
	$(PYTHON) tests/fit_width_test.py
	./build/draft_router_test
	$(PYTHON) tests/fit_draft_test.py

build/width_router_test: $(OBJ)/tests/width_router_test.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

build/draft_router_test: $(OBJ)/tests/draft_router_test.o
	$(CC) $(LDFLAGS) $^ -lm -o $@
