# The Nano GGUF next-token head and a model-free check of its layout and graphs.
ENGINE_SOURCES += src/nemochonk_mtp.c src/nemochonk_mtp_plan.c
STAGE_AIR += build/nemochonk_mtp.air

build/nemochonk_mtp_test: $(OBJ)/tests/nemochonk_mtp_test.o $(OBJ)/src/nemochonk_mtp_plan.o \
    $(OBJ)/src/gguf.o $(OBJ)/src/nemochonk_attn.o $(OBJ)/src/nemochonk_moe.o $(QWEN35_OPS)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: nemochonk-mtp-test
nemochonk-mtp-test: build/nemochonk_mtp_test
	$(PYTHON) -I tests/nemochonk_mtp_test.py build/nemochonk_mtp_test
portable-test: nemochonk-mtp-test
