# Shared by the decoder, LFM3, Dory2.0 and Qwen4-Exp.
ENGINE_SOURCES += src/row_engine.c

build/row_engine_test: $(OBJ)/tests/row_engine_test.o $(OBJ)/src/row_engine.o \
    $(OBJ)/src/conversation_park.o $(OBJ)/src/turn_state.o $(OBJ)/src/park_copy.o \
    $(OBJ)/src/park_store.o $(OBJ)/src/logit_sampler.o $(OBJ)/src/score_groups.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: row-engine-test
row-engine-test: build/row_engine_test
	build/row_engine_test

portable-test: row-engine-test
