.PHONY: parking-pages-test
parking-pages-test: build/parking_pages_test
	build/parking_pages_test

portable-test: parking-pages-test

build/parking_pages_test: $(OBJ)/tests/parking_pages_test.o $(OBJ)/src/qwen4_park.o $(OBJ)/src/turn_state.o $(OBJ)/src/park_copy.o $(OBJ)/src/park_store.o
	$(CC) $(LDFLAGS) $^ -o $@
