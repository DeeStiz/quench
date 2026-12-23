# Optional Apple Silicon image CLI and dynamically loaded server image lane.
# Keep MLX C out of the chat engine: quench-server dlopen()s quench_image_lane.dylib
# only when --image-model is configured.
KLEIN_CORE := $(addprefix $(OBJ)/src/,klein_tensor.o klein_text.o klein_dit.o klein_vae.o image_io.o weight_read.o)
KLEIN_OBJ := $(KLEIN_CORE) $(OBJ)/src/image_main.o
KLEIN_LANE_OBJ := $(KLEIN_CORE) $(OBJ)/src/image_engine.o
MLX_PREFIX ?= /opt/homebrew
$(KLEIN_OBJ) $(OBJ)/src/image_engine.o: CPPFLAGS += -I$(MLX_PREFIX)/include

build/quench-image: $(KLEIN_OBJ) $(OBJ)/src/flow.o $(TOKENIZER) $(CHECKPOINT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -L$(MLX_PREFIX)/lib -Wl,-rpath,$(MLX_PREFIX)/lib -lmlxc -framework Foundation -framework CoreGraphics -framework ImageIO -o $@

build/quench_image_lane.dylib: $(KLEIN_LANE_OBJ) $(OBJ)/src/flow.o $(TOKENIZER) $(CHECKPOINT)
	$(CC) $(LDFLAGS) -dynamiclib $^ $(JSON_LIBS) -L$(MLX_PREFIX)/lib -Wl,-rpath,$(MLX_PREFIX)/lib -lmlxc -framework Foundation -framework CoreGraphics -framework ImageIO -o $@

$(OBJ)/tests/klein_cpu_test.o: CPPFLAGS += -I$(MLX_PREFIX)/include
build/klein_cpu_test: $(OBJ)/tests/klein_cpu_test.o $(OBJ)/src/klein_tensor.o $(OBJ)/src/flow.o $(OBJ)/src/weight_read.o
	$(CC) $(LDFLAGS) $^ -L$(MLX_PREFIX)/lib -Wl,-rpath,$(MLX_PREFIX)/lib -lmlxc -o $@

.PHONY: image-test
image-test: build/klein_cpu_test build/image_decode_test build/quench-image build/quench_image_lane.dylib
	build/klein_cpu_test
	build/image_decode_test
	$(PYTHON) tests/image_test.py

build/image_decode_test: $(OBJ)/tests/image_decode_test.o $(OBJ)/src/image_io.o
	$(CC) $(LDFLAGS) $^ -framework CoreFoundation -framework CoreGraphics -framework ImageIO -o $@

$(OBJ)/tests/klein_probe.o: CPPFLAGS += -I$(MLX_PREFIX)/include
build/klein_probe: $(OBJ)/tests/klein_probe.o $(OBJ)/src/klein_tensor.o $(OBJ)/src/klein_text.o $(OBJ)/src/weight_read.o
	$(CC) $(LDFLAGS) $^ -L$(MLX_PREFIX)/lib -lmlxc -o $@
