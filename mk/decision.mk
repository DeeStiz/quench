# Non-generative, CPU-only System One inference.
DECISION := $(OBJ)/src/decision_config.o $(OBJ)/src/decision.o $(OBJ)/src/decision_prompt.o
build/quench-server: $(DECISION)
build/quench-decision: $(OBJ)/src/decision_main.o $(DECISION) $(CHECKPOINT) $(TOKENIZER)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -framework Accelerate -o $@
all: build/quench-decision

DECISION_MODEL ?= $(HOME)/models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4
.PHONY: decision-read-test
decision-read-test: build/quench-server
	$(PYTHON) tests/decision_read_test.py "$(DECISION_MODEL)"

DECISION_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python
build/decision_prompt_cli: $(OBJ)/tests/decision_prompt_cli.o $(DECISION) $(CHECKPOINT) $(TOKENIZER)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -framework Accelerate -o $@

.PHONY: decision-test
decision-test: build/decision_prompt_cli
	$(DECISION_PYTHON) tests/decision_prompt_test.py "$(DECISION_MODEL)"
