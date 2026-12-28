# Nemotron-H adapter (config, host-RAM parking, Mamba2 + GQA + MoE backbone).
ENGINE_SOURCES += src/nemotron_h_config.c src/nemotron_h_park.c src/nemotron_h_graph.c src/nemotron_h.c
STAGE_AIR += build/nemotron_h.air

NEMOTRON_H_MODEL ?= $(HOME)/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit

build/nemotron_h_park_test: $(OBJ)/tests/nemotron_h_park_test.o $(OBJ)/src/nemotron_h_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o $(OBJ)/src/nemotron_h_config.o $(OBJ)/src/affine_format.o $(OBJ)/src/decode_graph.o $(CHECKPOINT) Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/nemotron_h_park_test.o $(OBJ)/src/nemotron_h_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o $(OBJ)/src/nemotron_h_config.o $(OBJ)/src/affine_format.o $(OBJ)/src/decode_graph.o $(CHECKPOINT) $(JSON_LIBS) -lm -o $@

.PHONY: nemotron-h-manifest nemotron-h-chat-test nemotron-h-park-test
nemotron-h-manifest: build/nemotron_h_manifest_cli
	build/nemotron_h_manifest_cli "$(NEMOTRON_H_MODEL)"

nemotron-h-chat-test: build/tokenizer_cli build/chat_cli
	$(PYTHON) tests/nemotron_h_chat_test.py "$(NEMOTRON_H_MODEL)"

nemotron-h-park-test: build/nemotron_h_park_test
	build/nemotron_h_park_test

portable-test: nemotron-h-park-test
