# Prompt projections on 8-bit inputs (docs/int8-prefill.md) and the tools that
# judge their quality.
ENGINE_SOURCES += src/int8_prefill.c
STAGE_AIR += build/int8_prefill.air

build/int8_prefill_test: $(OBJ)/tests/int8_prefill_test.o $(OBJ)/src/int8_prefill.o \
    $(OBJ)/src/hardware_common.o $(OBJ)/src/decode_graph.o Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) -lm -o $@

.PHONY: int8-prefill-test logit-score-test
int8-prefill-test: build/int8_prefill_test
	./build/int8_prefill_test
logit-score-test:
	$(PYTHON) tests/logit_score_test.py
portable-test: int8-prefill-test logit-score-test
