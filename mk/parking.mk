.PHONY: parking-pages-test
parking-pages-test: build/parking_pages_test
	$<

build/parking_pages_test: $(OBJ)/tests/parking_pages_test.o
	$(CC) $(LDFLAGS) -Wl,-dead_strip $< -o $@
