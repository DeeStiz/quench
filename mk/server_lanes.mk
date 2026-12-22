# Multi-lane GPU memory budget coordinator and media/voice/video lane helpers.
build/quench-server: $(OBJ)/src/server_lanes.o $(OBJ)/src/server_media.o \
  $(OBJ)/src/server_progress.o $(OBJ)/src/server_media_http.o \
  $(OBJ)/src/server_http.o $(OBJ)/src/server_access.o $(OBJ)/src/server_connections.o \
  $(OBJ)/src/server_paths.o $(OBJ)/src/server_catalog_http.o \
  $(OBJ)/src/server_cli.o $(OBJ)/src/server_help.o
build/quench-server: LDFLAGS += -framework CoreFoundation -framework CoreGraphics -framework ImageIO

build/server_lanes_test: $(OBJ)/tests/server_lanes_test.o $(OBJ)/src/server_lanes.o $(OBJ)/src/server_media.o $(OBJ)/src/server_paths.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/server_lanes_test.o $(OBJ)/src/server_lanes.o $(OBJ)/src/server_media.o $(OBJ)/src/server_paths.o -framework CoreFoundation -framework CoreGraphics -framework ImageIO -o $@

.PHONY: server-lanes-test
server-lanes-test: build/server_lanes_test
	./build/server_lanes_test
