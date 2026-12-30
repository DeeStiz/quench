# Live conversation reuse, prompt marks and host-RAM parking
# (src/conversation_park.c, no Metal), with its CPU store test.
ENGINE_SOURCES += src/conversation_park.c

build/conversation_park_test: $(OBJ)/tests/conversation_park_test.o $(OBJ)/src/conversation_park.o $(OBJ)/src/turn_state.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/conversation_park_test.o $(OBJ)/src/conversation_park.o $(OBJ)/src/turn_state.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o -o $@

.PHONY: conversation-park-test
conversation-park-test: build/conversation_park_test
	build/conversation_park_test

portable-test: conversation-park-test
