# The decoder that plain language models share (docs/roadmap-models.md): config,
# graph, engine loop and its kernels.
ENGINE_SOURCES += src/decoder_config.c src/decoder_graph.c src/decoder.c
STAGE_AIR += build/decoder.air build/decoder_attention.air

build/decoder_config_test: $(OBJ)/tests/decoder_config_test.o $(OBJ)/src/decoder_config.o \
    $(OBJ)/src/affine_format.o $(OBJ)/src/decode_graph.o $(CHECKPOINT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: decoder-config-test
decoder-config-test: build/decoder_config_test
	build/decoder_config_test

ifeq ($(shell uname -s),Darwin)
build/decoder_graph_test: LDFLAGS += -framework Foundation -framework Metal
endif
build/decoder_graph_test: $(OBJ)/tests/decoder_graph_test.o $(OBJ)/src/affine_quantize.o \
    $(filter-out $(OBJ)/src/check.o,$(PLAN)) $(CHECKPOINT) Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) $(JSON_LIBS) -lm -o $@

.PHONY: decoder-graph-test
decoder-graph-test: build/decoder_graph_test
	build/decoder_graph_test
portable-test: decoder-graph-test

.PHONY: decoder-chat-test
decoder-chat-test: build/chat_cli
	$(PYTHON) tests/decoder_chat_test.py build/chat_cli
portable-test: decoder-chat-test
