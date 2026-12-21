# Gemma 4 text tower (12B Unified, 26B-A4B MoE, 31B Dense).
# Modular split: gemma4_config (config + role binder), gemma4_moe (router +
# sparse SwitchGLU experts), gemma4_park (host-RAM KV parking), gemma4 (text
# backbone + decode loop).
ENGINE_SOURCES += src/gemma4_config.c src/gemma4_moe.c src/gemma4_park.c src/gemma4.c
STAGE_AIR += build/gemma4.air build/gemma4_moe.air

GEMMA4_MODEL ?= $(HOME)/models/gemma-4-12B-it-4bit

build/gemma4_config_test: $(OBJ)/tests/gemma4_config_test.o $(OBJ)/src/gemma4_config.o $(OBJ)/src/checkpoint.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/gemma4_config_test.o $(OBJ)/src/gemma4_config.o $(OBJ)/src/checkpoint.o $(JSON_LIBS) -lm -o $@

build/gemma4_park_test: $(OBJ)/tests/gemma4_park_test.o $(OBJ)/src/gemma4_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/gemma4_park_test.o $(OBJ)/src/gemma4_park.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o -o $@

.PHONY: gemma4-config-test gemma4-park-test gemma4-chat-test
gemma4-config-test: build/gemma4_config_test
	./build/gemma4_config_test

gemma4-park-test: build/gemma4_park_test
	build/gemma4_park_test

portable-test: gemma4-config-test gemma4-park-test

gemma4-chat-test: build/chat_cli build/tokenizer_cli
	$(PYTHON) tests/gemma4_chat_test.py "$(GEMMA4_MODEL)"
