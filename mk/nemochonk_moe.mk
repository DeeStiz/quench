# NemoChonk latent MoE on Metal (docs/nemochonk.md#latent-moe-on-metal-srcnemochonk_moe):
# the ncm_* kernels (src/nemochonk_moe.metal) and their Metal-free emit
# helpers (src/nemochonk_moe.c). The engine is src/nemochonk.c (mk/nemochonk.mk).
ENGINE_SOURCES += src/nemochonk_moe.c
STAGE_AIR += build/nemochonk_moe.air

# Model-free: dimensions, the expert table, sizes, the signature table
# against the .metal source and the op lists (portable-test; this file is in
# mk/portable-files).
build/nemochonk_moe_unit_test: $(OBJ)/tests/nemochonk_moe_unit_test.o $(OBJ)/src/nemochonk_moe.o \
    $(OBJ)/src/qwen35_ops.o $(OBJ)/src/decode_graph.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: nemochonk-moe-unit-test nemochonk-moe-fixture nemochonk-moe-gpu-test
nemochonk-moe-unit-test: build/nemochonk_moe_unit_test
	build/nemochonk_moe_unit_test src/nemochonk_moe.metal
portable-test: nemochonk-moe-unit-test

# Oracle fixture (CPU, about 2 minutes; reads about 4 GiB through the oracle
# and 3.2 GiB of MXFP4 experts to pack, writes about 2.6 GB): the Python oracle through block 4 on 512 IDs, then MoE blocks 3
# and 4 requantised (experts 2/3/4-bit by expert ID, the rest q4g64 and
# q8g64). Needs the oracle's environment (torch, safetensors, mistral-common).
# Run it before the GPU window; the GPU goal does not rebuild it.
NEMOCHONK_PYTHON ?= build/venv/bin/python
NEMOCHONK_MOE_FIXTURE ?= build/nemochonk_moe
nemochonk-moe-fixture:
	nice -n 10 $(NEMOCHONK_PYTHON) -I tools/nemochonk_moe_fixture.py --model "$(MISTRAL5_MODEL)" \
	    --out "$(NEMOCHONK_MOE_FIXTURE)"

# GPU (exclusive window): prefill and decode against the fixture.
nemochonk-moe-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(NEMOCHONK_PYTHON) -I tests/nemochonk_moe_test.py \
	    "$(NEMOCHONK_MOE_FIXTURE)" build/stage_device.dylib build/stages.metallib

# GPU (exclusive window): the layers an oQ4e export stores differently, on
# random weights (docs/nemochonk.md#mlx-files). Needs numpy only.
.PHONY: nemochonk-mlx-gpu-test
nemochonk-mlx-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(NEMOCHONK_PYTHON) -I tests/nemochonk_mlx_gpu_test.py \
	    build/stage_device.dylib build/stages.metallib
