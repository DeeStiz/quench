# Opt-in stable-diffusion.cpp C API with embedded Metal kernels.
SD_PREFIX ?= $(HOME)/.local/share/quench/sd-bb5af6a8
SD_M5_PREFIX ?= $(HOME)/.local/share/quench/sd-bb5af6a8-m5
SD_LIB := $(SD_PREFIX)/lib/libstable-diffusion.dylib
MEDIA_OBJ := $(OBJ)/src/media_main.o $(OBJ)/src/media_output.o $(OBJ)/src/ltx_generate.o $(OBJ)/src/ltx_cache.o $(OBJ)/src/ltx_decode.o $(OBJ)/src/ltx_dit.o $(OBJ)/src/ltx_audio.o $(OBJ)/src/ltx_upscale.o
$(OBJ)/src/ltx_decode.o $(OBJ)/src/ltx_dit.o $(OBJ)/src/ltx_audio.o $(OBJ)/src/ltx_upscale.o: CPPFLAGS += -I$(MLX_PREFIX)/include
$(MEDIA_OBJ) $(OBJ)/tests/media_output_test.o $(OBJ)/tests/ltx_cache_test.o $(OBJ)/tests/ltx_batch_test.o: CPPFLAGS += -I$(SD_PREFIX)/include
MEDIA_LIBS = -Wl,-rpath,$(SD_PREFIX)/lib -framework Foundation -framework CoreGraphics -framework ImageIO

# Both builds use the same pinned C ABI. Keep the two rpaths distinct so
# installing the experimental kernel never changes the reference executable.
build/quench-media-m5: override SD_PREFIX = $(SD_M5_PREFIX)
build/quench-media-m5: $(SD_M5_PREFIX)/lib/libstable-diffusion.dylib
build/quench-media: $(SD_LIB)
build/quench-media build/quench-media-m5: $(MEDIA_OBJ) $(OBJ)/src/klein_tensor.o $(OBJ)/src/image_io.o $(OBJ)/src/weight_read.o
	$(CC) $(LDFLAGS) $^ $(MEDIA_LIBS) $(JSON_LIBS) -L$(MLX_PREFIX)/lib -lmlxc -o $@

build/media_output_test: $(OBJ)/tests/media_output_test.o $(OBJ)/src/media_output.o $(OBJ)/src/image_io.o $(SD_LIB)
	$(CC) $(LDFLAGS) $^ $(MEDIA_LIBS) -o $@

build/ltx_cache_test: $(OBJ)/tests/ltx_cache_test.o $(OBJ)/src/ltx_cache.o $(SD_LIB)
	$(CC) $(LDFLAGS) $^ $(MEDIA_LIBS) -o $@

build/ltx_batch_test: $(OBJ)/tests/ltx_batch_test.o $(OBJ)/src/ltx_generate.o $(OBJ)/src/ltx_cache.o $(SD_LIB)
	$(CC) $(LDFLAGS) $^ $(MEDIA_LIBS) $(JSON_LIBS) -o $@

.PHONY: media-test
media-test: build/quench-media build/media_output_test build/ltx_cache_test build/ltx_batch_test build/quench-ltx-pack
	$(PYTHON) tests/media_test.py

build/quench-ltx-pack: tools/ltx_pack.c src/ltx.h $(SD_LIB) | build
	$(CC) $(CPPFLAGS) $(STRICT) -Isrc -I$(SD_PREFIX)/include $< $(LDFLAGS) $(SD_LIB) $(MEDIA_LIBS) -o $@

build/quench-ltx-mlx-pack: tools/ltx_mlx_pack.c | build
	$(CC) $(CPPFLAGS) $(STRICT) $(JSON_CFLAGS) $< $(LDFLAGS) $(JSON_LIBS) -lm -lpthread -o $@

# Optional synthetic comparison using the same ggml headers as the provider.
build/ltx_matmul_test: tests/ltx_matmul_test.c $(SD_LIB) | build
	$(CC) $(CPPFLAGS) $(STRICT) -Ibuild/ref/sd/ggml/include $^ $(LDFLAGS) -Wl,-rpath,$(SD_PREFIX)/lib -o $@
