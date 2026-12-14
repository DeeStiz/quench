# Gemma 4 Unified 12B text tower. Reuses the shared affine matrix helpers.
ENGINE_SOURCES += src/gemma4.c
STAGE_AIR += build/gemma4.air

GEMMA4_MODEL ?= $(HOME)/models/gemma-4-12B-it-4bit
.PHONY: gemma4-chat-test
gemma4-chat-test: build/chat_cli build/tokenizer_cli
	$(PYTHON) tests/gemma4_chat_test.py "$(GEMMA4_MODEL)"
