# System One inference on Metal 4 or Accelerate.
STAGE_AIR += build/decision.air
DECISION := $(OBJ)/src/decision_config.o $(OBJ)/src/decision.o $(OBJ)/src/decision_prompt.o \
            $(OBJ)/src/decision_metal.o $(OBJ)/src/stage_device.o $(OBJ)/src/stage_session.o \
            $(STAGE_HARDWARE)
build/quench-server: $(DECISION)
build/quench-decision: $(OBJ)/src/decision_main.o $(DECISION) $(CHECKPOINT) $(TOKENIZER)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) $(APPLE_LIBS) -framework Accelerate -o $@
all: build/quench-decision

DECISION_MODEL ?= $(HOME)/models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4
.PHONY: decision-read-test decision-gpu-test
decision-gpu-test: build/quench-server build/quench-decision build/stages.metallib
	QUENCH_PROFILE_DECISION=1 /bin/sh tests/qwen35_gpu_guard.sh $(PYTHON) tests/decision_read_test.py "$(DECISION_MODEL)" --metal

decision-read-test: build/quench-server
	$(PYTHON) tests/decision_read_test.py "$(DECISION_MODEL)"

DECISION_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python
build/decision_prompt_cli: $(OBJ)/tests/decision_prompt_cli.o $(DECISION) $(CHECKPOINT) $(TOKENIZER)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) $(APPLE_LIBS) -framework Accelerate -o $@

.PHONY: decision-test
decision-test: build/decision_prompt_cli
	$(DECISION_PYTHON) tests/decision_prompt_test.py "$(DECISION_MODEL)"
