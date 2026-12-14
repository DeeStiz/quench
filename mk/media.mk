# Opt-in stable-diffusion.cpp C API with embedded Metal kernels.
SD_PREFIX ?= $(HOME)/.local/share/quench/sd-bb5af6a8
SD_LIB := $(SD_PREFIX)/lib/libstable-diffusion.dylib
MEDIA_OBJ := $(OBJ)/src/media_main.o $(OBJ)/src/media_output.o $(OBJ)/src/ltx_generate.o $(OBJ)/src/ltx_decode.o
$(OBJ)/src/ltx_decode.o: CPPFLAGS += -I$(MLX_PREFIX)/include
$(MEDIA_OBJ) $(OBJ)/tests/media_output_test.o: CPPFLAGS += -I$(SD_PREFIX)/include
MEDIA_LIBS = -Wl,-rpath,$(SD_PREFIX)/lib -framework Foundation -framework CoreGraphics -framework ImageIO

build/quench-media: $(MEDIA_OBJ) $(OBJ)/src/klein_tensor.o $(OBJ)/src/image_io.o $(SD_LIB)
	$(CC) $(LDFLAGS) $^ $(MEDIA_LIBS) $(JSON_LIBS) -L$(MLX_PREFIX)/lib -lmlxc -o $@

build/media_output_test: $(OBJ)/tests/media_output_test.o $(OBJ)/src/media_output.o $(OBJ)/src/image_io.o $(SD_LIB)
	$(CC) $(LDFLAGS) $^ $(MEDIA_LIBS) -o $@

.PHONY: media-test
media-test: build/quench-media build/media_output_test
	$(PYTHON) tests/media_test.py
