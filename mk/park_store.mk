# Pure-C23 F_NOCACHE content-addressed persistent SSD parking/prefix store.
build/park_store_test: $(OBJ)/tests/park_store_test.o $(OBJ)/src/park_store.o
	$(CC) $(LDFLAGS) $^ -o $@

.PHONY: park-store-test
park-store-test: build/park_store_test
	build/park_store_test

portable-test: park-store-test
