# Mistral 5 NemoChonk (docs/nemochonk.md): the params.json reader, tensor
# check, requantised sizes and memory plan over a tiny synthetic consolidated
# checkpoint it writes (no GPU, no model; make test runs it on Linux, so
# this file is in mk/portable-files). Pass MISTRAL5_MODEL to also check a real
# checkpoint. The tokenizer and chat checks need the model's tekken.json and
# mistral-common 2.0.0rc1 (the oracle; tests only) in $(PYTHON)'s environment.
MISTRAL5_MODEL ?= $(HOME)/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL

MISTRAL5_READER := $(filter-out $(OBJ)/src/check.o,$(PLAN)) $(CHECKPOINT)
MISTRAL5_TESTS := build/mistral5_config_test build/nemochonk_mlx_test
ifeq ($(shell uname -s),Darwin)
$(MISTRAL5_TESTS): LDFLAGS += -framework Foundation -framework Metal -framework IOKit
else
$(MISTRAL5_TESTS): LDFLAGS += -pthread
endif
$(MISTRAL5_TESTS): build/%: $(OBJ)/tests/%.o $(MISTRAL5_READER)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: mistral5-config-test mistral5-check mistral5-tokenizer-test mistral5-chat-test \
    nemochonk-converted-check
mistral5-config-test: build/mistral5_config_test build/quench
	build/mistral5_config_test build/mistral5_fixture
	build/quench check build/mistral5_fixture --memory-gib 48 > /dev/null

# Synthetic exported checkpoints: the full IQ2_S GGUF directory over a
# sparse file, a tiny oQ MLX file and both tokenizers against tekken.json.
# NEMOCHONK_MLX_MODEL also checks a real export.
.PHONY: nemochonk-mlx-test nemochonk-tokenizer-json-test nemochonk-gguf-test
portable-test: nemochonk-mlx-test nemochonk-tokenizer-json-test nemochonk-gguf-test
nemochonk-gguf-test: build/quench
	$(PYTHON) tests/nemochonk_gguf_test.py build/quench

nemochonk-mlx-test: build/nemochonk_mlx_test build/quench
	build/nemochonk_mlx_test build/nemochonk_mlx_fixture $(NEMOCHONK_MLX_MODEL)
	build/quench check build/nemochonk_mlx_fixture --memory-gib 48 > /dev/null
nemochonk-tokenizer-json-test: build/tokenizer_cli
	$(PYTHON) tests/nemochonk_tokenizer_json_test.py build/tokenizer_cli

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
	$(PYTHON) -I tests/mistral5_tokenizer_test.py "$(NEMOCHONK_MODEL)" build/tokenizer_cli

mistral5-chat-test: build/chat_cli
	$(PYTHON) -I tests/mistral5_chat_test.py "$(NEMOCHONK_MODEL)" build/chat_cli

# quench-server's Mistral 5 chat path over HTTP with no weights or GPU: the
# stub engine (tests/server_stub_engine.c) records each prompt and replays
# scripted output IDs; mistral-common 2.0.0rc1 is the oracle (tests only).
.PHONY: mistral5-server-test
mistral5-server-test: build/quench-server-stub
	$(PYTHON) -I tests/mistral5_server_test.py build/quench-server-stub "$(NEMOCHONK_MODEL)"
