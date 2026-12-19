# Mistral 5 NemoChonk (docs/nemochonk.md): the params.json reader, tensor
# check, requantised sizes and memory plan over a tiny synthetic consolidated
# checkpoint it writes (no GPU, no model; make test runs it on Linux, so
# this file is in mk/portable-files). Pass MISTRAL5_MODEL to also check a real
# checkpoint. The tokenizer and chat checks need the model's tekken.json and
# mistral-common 2.0.0rc1 (the oracle; tests only) in $(PYTHON)'s environment.
MISTRAL5_MODEL ?= $(HOME)/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL

MISTRAL5_TEST := $(OBJ)/tests/mistral5_config_test.o $(filter-out $(OBJ)/src/check.o,$(PLAN)) $(CHECKPOINT)
ifeq ($(shell uname -s),Darwin)
build/mistral5_config_test: LDFLAGS += -framework Foundation -framework Metal
else
build/mistral5_config_test: LDFLAGS += -pthread
endif
build/mistral5_config_test: $(MISTRAL5_TEST)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: mistral5-config-test mistral5-check mistral5-tokenizer-test mistral5-chat-test \
    nemochonk-converted-check
mistral5-config-test: build/mistral5_config_test build/quench
	build/mistral5_config_test build/mistral5_fixture
	build/quench check build/mistral5_fixture --memory-gib 48 > /dev/null

# The real checkpoint: every params.json field and tensor, then the plan.
mistral5-check: build/mistral5_config_test build/quench
	build/mistral5_config_test build/mistral5_fixture "$(MISTRAL5_MODEL)"
	build/quench check "$(MISTRAL5_MODEL)" || test $$? -eq 1

# The converted checkpoint (tools/nemochonk_convert.py): quench_nemochonk.json,
# every tensor and expert table, then the plan as the engine binds it.
NEMOCHONK_MODEL ?= $(HOME)/models/NemoChonk-95B-A7B-KS33mg-quench
nemochonk-converted-check: build/mistral5_config_test build/quench
	build/mistral5_config_test build/nemochonk_converted_fixture "$(NEMOCHONK_MODEL)"
	build/quench check "$(NEMOCHONK_MODEL)" || test $$? -eq 1

mistral5-tokenizer-test: build/tokenizer_cli
	$(PYTHON) -I tests/mistral5_tokenizer_test.py "$(MISTRAL5_MODEL)" build/tokenizer_cli

mistral5-chat-test: build/chat_cli
	$(PYTHON) -I tests/mistral5_chat_test.py "$(MISTRAL5_MODEL)" build/chat_cli

# quench-server's Mistral 5 chat path over HTTP with no weights or GPU: the
# stub engine (tests/server_stub_engine.c) records each prompt and replays
# scripted output IDs; mistral-common 2.0.0rc1 is the oracle (tests only).
.PHONY: mistral5-server-test
mistral5-server-test: build/quench-server-stub
	$(PYTHON) -I tests/mistral5_server_test.py build/quench-server-stub "$(MISTRAL5_MODEL)"
