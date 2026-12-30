# Multi-lane GPU memory budget coordinator and media/voice/video lane helpers.
build/quench-server: $(OBJ)/src/server_lanes.o $(OBJ)/src/server_media.o \
  $(OBJ)/src/server_progress.o $(OBJ)/src/server_media_http.o \
  $(OBJ)/src/server_http.o $(OBJ)/src/server_access.o $(OBJ)/src/server_connections.o \
  $(OBJ)/src/server_paths.o $(OBJ)/src/server_catalog_http.o \
  $(OBJ)/src/server_cli.o $(OBJ)/src/server_options.o $(OBJ)/src/server_tool_context.o $(OBJ)/src/server_help.o
build/quench-server: LDFLAGS += -framework CoreFoundation -framework CoreGraphics -framework ImageIO

build/server_lanes_test: $(OBJ)/tests/server_lanes_test.o $(OBJ)/src/server_lanes.o $(OBJ)/src/server_media.o $(OBJ)/src/server_paths.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/server_lanes_test.o $(OBJ)/src/server_lanes.o $(OBJ)/src/server_media.o $(OBJ)/src/server_paths.o -framework CoreFoundation -framework CoreGraphics -framework ImageIO -o $@

.PHONY: server-lanes-test
server-lanes-test: build/server_lanes_test
	./build/server_lanes_test

# Image edits and transcriptions through the real HTTP path, over lanes that
# need no model (tests/stub_lane.c).
build/stub_image_lane.dylib: STUB_LANE = -DSTUB_IMAGE
build/stub_image_lane.dylib build/stub_voice_lane.dylib: tests/stub_lane.c src/image_engine.h src/voice_engine.h src/lane_abi.h Makefile | build
	$(CC) $(STRICT) $(LDFLAGS) $(STUB_LANE) -shared -fPIC $< -o $@

.PHONY: server-media-http-test
server-media-http-test: build/quench-server-stub build/stub_image_lane.dylib build/stub_voice_lane.dylib
	$(PYTHON) tests/server_media_http_test.py $^
