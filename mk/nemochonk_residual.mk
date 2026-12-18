# NemoChonk wide residual on Metal (docs/nemochonk.md#wide-residual-on-metal-srcnemochonk_residual):
# the ncr_* kernels (src/nemochonk_residual.metal), their Metal-free emit
# helpers and the block assembly over the GDP, attention and MoE helpers
# (src/nemochonk_residual.c). The engine is src/nemochonk.c (mk/nemochonk.mk).
ENGINE_SOURCES += src/nemochonk_residual.c
STAGE_AIR += build/nemochonk_residual.air

# Model-free: dimensions, sizes, the signature table against the .metal
# source, the residual ops and every block shape's op list (portable-test;
# this file is in mk/portable-files).
build/nemochonk_residual_unit_test: $(OBJ)/tests/nemochonk_residual_unit_test.o \
    $(OBJ)/src/nemochonk_residual.o $(OBJ)/src/nemochonk_gdp.o $(OBJ)/src/nemochonk_attn.o \
    $(OBJ)/src/nemochonk_moe.o $(OBJ)/src/qwen35_ops.o $(OBJ)/src/decode_graph.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: nemochonk-residual-unit-test nemochonk-residual-fixture nemochonk-residual-gpu-test
nemochonk-residual-unit-test: build/nemochonk_residual_unit_test
	build/nemochonk_residual_unit_test src/nemochonk_residual.metal
portable-test: nemochonk-residual-unit-test

# Oracle fixture (CPU, under nice): the Python oracle over all 40 blocks on
# 512 IDs (the real final streams for the readout), then blocks 0 to 4
# requantised and rerun as one chain with the oracle's own pieces. Writes
# about 3.3 GB (two layers of packed experts and the reference streams). Needs the oracle's environment
# (torch, safetensors, mistral-common). Run it before the GPU window; the GPU
# goal does not rebuild it.
NEMOCHONK_PYTHON ?= build/venv/bin/python
NEMOCHONK_RESIDUAL_FIXTURE ?= build/nemochonk_residual
nemochonk-residual-fixture:
	nice -n 10 $(NEMOCHONK_PYTHON) -I tools/nemochonk_residual_fixture.py --model "$(MISTRAL5_MODEL)" \
	    --out "$(NEMOCHONK_RESIDUAL_FIXTURE)"

# GPU (exclusive window): blocks 0 to 4 chained on Metal against the fixture.
nemochonk-residual-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(NEMOCHONK_PYTHON) -I tests/nemochonk_residual_test.py \
	    "$(NEMOCHONK_RESIDUAL_FIXTURE)" build/stage_device.dylib build/stages.metallib
