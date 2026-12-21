# Pure-C23 deterministic turn-state snapshot for verification-block preemption.
ENGINE_SOURCES += src/turn_state.c

build/turn_state_test: $(OBJ)/tests/turn_state_test.o $(OBJ)/src/turn_state.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/turn_state_test.o $(OBJ)/src/turn_state.o -o $@

.PHONY: turn-state-test
turn-state-test: build/turn_state_test
	build/turn_state_test

portable-test: turn-state-test
