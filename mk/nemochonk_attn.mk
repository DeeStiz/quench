# NemoChonk sparse attention on Metal (docs/nemochonk.md#sparse-attention-on-metal-srcnemochonk_attn):
# the nca_* kernels (src/nemochonk_attn.metal) and their Metal-free emit
# helpers (src/nemochonk_attn.c). The engine is src/nemochonk.c (mk/nemochonk.mk).
ENGINE_SOURCES += src/nemochonk_attn.c
STAGE_AIR += build/nemochonk_attn.air

# Model-free: dimensions, sizes, the signature table against the .metal
# source and the op lists (portable-test; this file is in mk/portable-files).
build/nemochonk_attn_unit_test: $(OBJ)/tests/nemochonk_attn_unit_test.o $(OBJ)/src/nemochonk_attn.o \
    $(OBJ)/src/qwen35_ops.o $(OBJ)/src/decode_graph.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: nemochonk-attn-unit-test nemochonk-attn-fixture nemochonk-attn-gpu-test
nemochonk-attn-unit-test: build/nemochonk_attn_unit_test
	build/nemochonk_attn_unit_test src/nemochonk_attn.metal
portable-test: nemochonk-attn-unit-test

# Oracle fixture (CPU, about 20 s, reads about 1 GiB of the checkpoint):
# the Python oracle through the first attention block on 4,100 IDs, its
# matrices requantised to q4g64 and q8g64. Needs the oracle's environment
# (torch, safetensors, mistral-common). Run it before the GPU window; the
# GPU goal does not rebuild it.
NEMOCHONK_PYTHON ?= build/venv/bin/python
NEMOCHONK_ATTN_FIXTURE ?= build/nemochonk_attn
nemochonk-attn-fixture:
	nice -n 10 $(NEMOCHONK_PYTHON) -I tools/nemochonk_attn_fixture.py --model "$(MISTRAL5_MODEL)" \
	    --out "$(NEMOCHONK_ATTN_FIXTURE)"

# GPU (exclusive window): prefill, decode, selection and rollback against the fixture.
nemochonk-attn-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(NEMOCHONK_PYTHON) -I tests/nemochonk_attn_test.py \
	    "$(NEMOCHONK_ATTN_FIXTURE)" build/stage_device.dylib build/stages.metallib
