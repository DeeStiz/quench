# Gemma 4 decode steps: src/gemma4_step.c builds their graph from the kernels of
# src/gemma4_step.metal and the ones of src/step_ops.metal.
ENGINE_SOURCES += src/gemma4_step.c
STAGE_AIR += build/gemma4_step.air

build/gemma4_step_graph_test: $$(call qd_objects,tests/gemma4_step_graph_test.c src/gemma4_ops.c \
    src/gemma4_step.c src/step_ops.c src/expert_layer.c src/exl3_graph.c \
    src/scratch_pool.c) $(QWEN35_OPS) Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) $(JSON_LIBS) -lm -o $@

.PHONY: gemma4-step-graph-test
gemma4-step-graph-test: build/gemma4_step_graph_test
	./build/gemma4_step_graph_test
portable-test: gemma4-step-graph-test

# The decode kernels against float64 with the replaced kernels' error as the
# yardstick, and blocks against one-row steps bit for bit (GPU, synthetic).
.PHONY: gemma4-step-test gemma4-decode-accuracy
gemma4-step-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/gemma4_step_test.py build/stage_device.dylib build/stages.metallib

# Real checkpoint: the decode kernels against the row kernels (near ties and
# mean KL), and copied drafts against plain decoding.
gemma4-decode-accuracy: build/qwen35_cli build/quench-generate build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_decode_accuracy.py "$(GEMMA4_MODEL)" --family gemma4
