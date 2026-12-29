VISION := $(OBJ)/src/nemochonk_vision.o $(OBJ)/src/nemochonk_vision_file.o $(OBJ)/src/inkling2_vision.o $(OBJ)/src/inkling2_vision_file.o $(OBJ)/src/gemma_media.o $(OBJ)/src/gemma_project.o $(OBJ)/src/gemma_mmproj.o $(OBJ)/src/gemma4_vit.o $(OBJ)/src/vision_tower.o $(OBJ)/src/lfm3_vision.o $(OBJ)/src/vision_adapter.o $(OBJ)/src/vision_metal.o $(OBJ)/src/vision.o $(OBJ)/src/vision_input.o
build/quench-server: $(VISION)
build/quench-server: LDFLAGS += -framework MetalPerformanceShaders -framework Accelerate -framework CoreGraphics -framework ImageIO -framework AVFoundation -framework CoreMedia

$(OBJ)/src/vision_input.o $(OBJ)/src/gemma_media.o $(OBJ)/src/vision_metal.o: $(OBJ)/src/%.o: src/%.m Makefile | $(OBJ)/src
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(JSON_CFLAGS) $(DEPFLAGS) -c $< -o $@

build/vision_input_test: $(OBJ)/tests/vision_input_test.o $(VISION) $(AFFINE_LOAD) $(CHECKPOINT) $(TOKENIZER)
	$(CC) $(LDFLAGS) $^ $(APPLE_LIBS) $(JSON_LIBS) -framework MetalPerformanceShaders -framework Accelerate -framework CoreGraphics -framework ImageIO -framework AVFoundation -framework CoreMedia -o $@

build/vision_math_test: $(OBJ)/tests/vision_math_test.o
	$(CC) $(LDFLAGS) -Wl,-dead_strip $< -framework Accelerate -o $@

.PHONY: vision-input-test
vision-input-test: build/vision_input_test build/vision_math_test
	build/vision_math_test
	build/vision_input_test $(if $(IMAGE_REQUEST),"$(MODEL)" "$(IMAGE_REQUEST)")

# Any connector's tower on raw pixels (tests/lfm3_oracle.py).
build/lfm3_vision_cli: $(OBJ)/tests/lfm3_vision_cli.o $(VISION) $(AFFINE_LOAD) $(CHECKPOINT) $(TOKENIZER)
	$(CC) $(LDFLAGS) $^ $(APPLE_LIBS) $(JSON_LIBS) -framework MetalPerformanceShaders -framework Accelerate -framework CoreGraphics -framework ImageIO -framework AVFoundation -framework CoreMedia -o $@
