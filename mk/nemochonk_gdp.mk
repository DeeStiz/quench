# NemoChonk GDP mixer on Metal (docs/nemochonk.md#gdp-mixer-on-metal-srcnemochonk_gdp): the
# ncg_* kernels (src/nemochonk_gdp.metal) and their Metal-free emit helpers
# (src/nemochonk_gdp.c). The engine is src/nemochonk.c (mk/nemochonk.mk).
ENGINE_SOURCES += src/nemochonk_gdp.c
STAGE_AIR += build/nemochonk_gdp.air

# Model-free: dimensions, sizes, the signature table against the .metal
# source and the op lists (portable-test; this file is in mk/portable-files).
build/nemochonk_gdp_unit_test: $(OBJ)/tests/nemochonk_gdp_unit_test.o $(OBJ)/src/nemochonk_gdp.o \
    $(OBJ)/src/qwen35_ops.o $(OBJ)/src/decode_graph.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: nemochonk-gdp-unit-test nemochonk-gdp-fixture nemochonk-gdp-gpu-test
nemochonk-gdp-unit-test: build/nemochonk_gdp_unit_test
	build/nemochonk_gdp_unit_test src/nemochonk_gdp.metal
portable-test: nemochonk-gdp-unit-test

# Oracle fixture (CPU, about 10 s, reads 3.4 GiB of the checkpoint): the
# Python oracle through block 4 and three GDP blocks requantised to q4g64 and
# q8g64. Needs the oracle's environment (torch, safetensors, mistral-common).
# Run it before the GPU window; the GPU goal does not rebuild it.
NEMOCHONK_PYTHON ?= build/venv/bin/python
NEMOCHONK_GDP_FIXTURE ?= build/nemochonk_gdp
nemochonk-gdp-fixture:
	nice -n 10 $(NEMOCHONK_PYTHON) -I tools/nemochonk_gdp_fixture.py --model "$(MISTRAL5_MODEL)" \
	    --out "$(NEMOCHONK_GDP_FIXTURE)"

# GPU (exclusive window): prefill, decode and rollback against the fixture.
nemochonk-gdp-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(NEMOCHONK_PYTHON) -I tests/nemochonk_gdp_test.py \
	    "$(NEMOCHONK_GDP_FIXTURE)" build/stage_device.dylib build/stages.metallib
