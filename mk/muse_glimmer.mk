# Muse Glimmer 1.5 text tower (fractional_q4 packed INT4, group_size 256).
ENGINE_SOURCES += src/muse_glimmer_config.c src/muse_glimmer_graph.c src/muse_glimmer_park.c src/muse_glimmer_draft.c src/muse_glimmer.c \
  src/muse_glimmer_prefix.c src/park_store.c
STAGE_AIR += build/muse_glimmer.air

MUSE_GLIMMER_MODEL ?= $(HOME)/models/Muse-Glimmer-1.5-30B-INT4

build/muse_glimmer_config_test: $(OBJ)/tests/muse_glimmer_config_test.o \
    $(OBJ)/src/muse_glimmer_config.o $(OBJ)/src/muse_glimmer_draft.o $(OBJ)/src/muse_glimmer_graph.o \
    $(OBJ)/src/scratch_pool.o $(OBJ)/src/decode_graph.o $(OBJ)/src/checkpoint.o Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) $(JSON_LIBS) -lm -o $@

.PHONY: muse-glimmer-config-test muse-glimmer-tokenizer-test muse-glimmer-chat-test
muse-glimmer-config-test: build/muse_glimmer_config_test
	./build/muse_glimmer_config_test
portable-test: muse-glimmer-config-test

muse-glimmer-tokenizer-test: build/tokenizer_cli
	$(PYTHON) tests/muse_glimmer_tokenizer_test.py "$(MUSE_GLIMMER_MODEL)" build/tokenizer_cli

muse-glimmer-chat-test: build/chat_cli build/tokenizer_cli
	$(PYTHON) tests/muse_glimmer_chat_test.py "$(MUSE_GLIMMER_MODEL)" build/chat_cli

.PHONY: muse-glimmer-park-test
muse-glimmer-park-test: build/muse_glimmer_park_test
	$<
build/muse_glimmer_park_test: $(OBJ)/tests/muse_glimmer_park_test.o $(OBJ)/src/muse_glimmer_park.o \
    $(OBJ)/src/park_store.o
	$(CC) $(LDFLAGS) $^ -o $@
portable-test: muse-glimmer-park-test

.PHONY: muse-glimmer-prefix-test
muse-glimmer-prefix-test: build/muse_glimmer_prefix_test
	$<
build/muse_glimmer_prefix_test: $(OBJ)/tests/muse_glimmer_prefix_test.o \
    $(OBJ)/src/muse_glimmer_park.o $(OBJ)/src/muse_glimmer_prefix.o $(OBJ)/src/park_store.o
	$(CC) $(LDFLAGS) $^ -o $@
portable-test: muse-glimmer-prefix-test

# The adapter on a recording stage. The test includes src/muse_glimmer.c.
.PHONY: muse-glimmer-request-test
muse-glimmer-request-test: build/muse_glimmer_request_test
	$<
build/muse_glimmer_request_test: $(OBJ)/tests/muse_glimmer_request_test.o $(OBJ)/src/muse_glimmer_config.o \
    $(OBJ)/src/muse_glimmer_draft.o $(OBJ)/src/muse_glimmer_graph.o $(OBJ)/src/muse_glimmer_park.o \
    $(OBJ)/src/muse_glimmer_prefix.o $(OBJ)/src/park_store.o $(OBJ)/src/scratch_pool.o $(OBJ)/src/decode_graph.o \
    $(OBJ)/src/checkpoint.o $(OBJ)/src/dflash.o $(OBJ)/src/logit_sampler.o $(OBJ)/src/turn_state.o
	$(CC) $(LDFLAGS) $(DEAD_STRIP_LDFLAGS) $^ $(JSON_LIBS) -lm -o $@
portable-test: muse-glimmer-request-test

.PHONY: muse-glimmer-compare-test
muse-glimmer-compare-test:
	$(PYTHON) tests/glimmer_compare_test.py
portable-test: muse-glimmer-compare-test
