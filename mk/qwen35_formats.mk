# MLX affine files at 4, 5, 6 and 8 bits: the config reader and manifest on
# synthetic files, and the kernel each matrix takes (CPU only).
build/qwen35_formats_test: $(OBJ)/tests/qwen35_formats_test.o $(call qd_objects,src/qwen35_config.c \
  src/qwen35_ops.c src/affine_format.c src/decode_graph.c) $(GGUF) Makefile | build
	$(CC) $(LDFLAGS) $(filter-out Makefile,$^) $(JSON_LIBS) -lm -o $@

.PHONY: qwen35-formats-test qwen35-formats-gpu-test
qwen35-formats-test: build/qwen35_formats_test
	./build/qwen35_formats_test

portable-test: qwen35-formats-test

# The 5 and 6-bit kernels against the same weights stored at 8 bits, bit for
# bit (GPU, synthetic).
qwen35-formats-gpu-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_formats_gpu_test.py build/stage_device.dylib build/stages.metallib
