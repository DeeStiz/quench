.PHONY: forward-trace-test
forward-trace-test:
	$(PYTHON) tests/check_forward_test.py

forward-test: forward-trace-test

# Instrumented native forward passes, only for tools/native_trace.py.
build/qwen4_trace.dylib: $(OBJ)/tests/trace_graph.o $(OBJ)/tests/trace_qwen4.o \
                         $$(filter-out $$(OBJ)/src/decode_build_layers.o $$(OBJ)/src/engine.o,$$(ENGINE_OBJECTS))
	$(CC) $(LDFLAGS) -dynamiclib -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@
