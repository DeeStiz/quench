.PHONY: stage-lifetime-test
$(OBJ)/tests/stage_lifetime_test.o: tests/stage_lifetime_test.m Makefile | $(OBJ)/tests
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(DEPFLAGS) -c $< -o $@

build/stage_lifetime_test: $(OBJ)/tests/stage_lifetime_test.o $(STAGE_HARDWARE)
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) -o $@

stage-lifetime-test: build/stage_lifetime_test build/stages.metallib
	build/stage_lifetime_test

stage-test: stage-lifetime-test

# Compiles the shaders for the GPUs of M1 to M4. Runs nothing on a GPU.
.PHONY: older-gpu-test
older-gpu-test: build/stages.metallib
	$(PYTHON) tools/older_gpu_kernels.py
