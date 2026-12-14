# Optional Apple Silicon image CLI. Keep MLX C out of the chat engine.
KLEIN_OBJ := $(addprefix $(OBJ)/src/,klein_tensor.o klein_text.o klein_dit.o klein_vae.o image_io.o image_main.o)
MLX_PREFIX ?= /opt/homebrew
$(KLEIN_OBJ): CPPFLAGS += -I$(MLX_PREFIX)/include

build/quench-image: $(KLEIN_OBJ) $(OBJ)/src/flow.o $(OBJ)/src/tokenizer.o $(CHECKPOINT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -L$(MLX_PREFIX)/lib -lmlxc -framework Foundation -framework CoreGraphics -framework ImageIO -o $@

$(OBJ)/tests/klein_cpu_test.o: CPPFLAGS += -I$(MLX_PREFIX)/include
build/klein_cpu_test: $(OBJ)/tests/klein_cpu_test.o $(OBJ)/src/klein_tensor.o $(OBJ)/src/flow.o
	$(CC) $(LDFLAGS) $^ -L$(MLX_PREFIX)/lib -lmlxc -o $@

.PHONY: image-test
image-test: build/klein_cpu_test build/quench-image
	build/klein_cpu_test
	$(PYTHON) tests/image_test.py

$(OBJ)/tests/klein_probe.o: CPPFLAGS += -I$(MLX_PREFIX)/include
build/klein_probe: $(OBJ)/tests/klein_probe.o $(OBJ)/src/klein_tensor.o $(OBJ)/src/klein_text.o
	$(CC) $(LDFLAGS) $^ -L$(MLX_PREFIX)/lib -lmlxc -o $@
