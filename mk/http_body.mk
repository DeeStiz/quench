# The fixed-length and incremental chunked paths share one receive buffer.
build/quench-server: $(OBJ)/src/http_body.o

.PHONY: http-body-test
http-body-test: build/http_body_test
	build/http_body_test

portable-test: http-body-test

build/http_body_test: $(OBJ)/tests/http_body_test.o $(OBJ)/src/http_body.o
	$(CC) $(LDFLAGS) $^ -o $@
