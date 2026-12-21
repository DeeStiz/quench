# Qwen3-TTS talker and code predictor on Metal (docs/qwen3-tts.md, stage b).
$(OBJ)/src/qwen3_tts_gpu.o: src/qwen3_tts_gpu.m mk/qwen3_tts.mk | $(OBJ)/src
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(JSON_CFLAGS) $(DEPFLAGS) -c $< -o $@

build/qwen3_tts.air: src/qwen3_tts.metal mk/qwen3_tts.mk | build
	$(METALC) -isysroot "$(MACOS_SDK)" -std=metal4.0 -mmacosx-version-min=26.2 -fmetal-math-mode=safe -fmodules-cache-path=build/module-cache $(DEPFLAGS) -c $< -o $@

build/qwen3_tts.metallib: build/qwen3_tts.air
	$(METALC) -isysroot "$(MACOS_SDK)" -o $@ $<

# GPU: run only in a quench-build gpu window (not a CPU goal).
build/qwen3_tts_talker_test: $(OBJ)/tests/qwen3_tts_talker_test.o $(OBJ)/src/qwen3_tts_gpu.o $(OBJ)/src/qwen3_tts_config.o $(CHECKPOINT) build/qwen3_tts.metallib
	$(CC) $(LDFLAGS) $(filter %.o,$^) $(JSON_LIBS) -lm -framework Foundation -framework Metal -o $@

# Reference dumps from tools/qwen3_tts_reference.py: a sampled run that stops
# by itself (--sample 1) and a greedy run, under QT_REF (default build/qwen3_tts;
# qwen3-tts-cpu-test reads QT_REF as one dump and runs model-free without it).
.PHONY: qwen3-tts-talker-test qwen3-tts-synthetic-gpu-test
qwen3-tts-talker-test: build/qwen3_tts_talker_test
	build/qwen3_tts_talker_test $(MODEL) $(or $(QT_REF),build/qwen3_tts)/sample1 $(or $(QT_REF),build/qwen3_tts)/ref1

# GPU: synthetic 0.6B-shaped (has_proj == 0) check; run only in a quench-build gpu window (not a CPU goal).
qwen3-tts-synthetic-gpu-test: build/qwen3_tts_talker_test
	build/qwen3_tts_talker_test --synthetic
