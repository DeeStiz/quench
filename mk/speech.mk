ORT_LIBS := $(shell pkg-config --libs libonnxruntime 2>/dev/null)
ORT_LIBDIR := $(shell pkg-config --variable=libdir libonnxruntime 2>/dev/null)
ifneq ($(ORT_LIBDIR),)
ORT_RPATH := -Wl,-rpath,$(ORT_LIBDIR)
endif
ifneq ($(ORT_LIBS),)
$(OBJ)/src/qwen_asr.o $(OBJ)/src/fish_voice.o $(OBJ)/src/supertonic.o: CPPFLAGS += -DFISH_ORT $(shell pkg-config --cflags libonnxruntime)
endif
# Refresh the optional voice objects when Runtime is added or removed.
VOICE_CONFIG := build/speech-$(if $(ORT_LIBS),onnx,system).stamp
$(VOICE_CONFIG): mk/speech.mk | build
	$(RM) build/speech-onnx.stamp build/speech-system.stamp
	touch $@
$(OBJ)/src/qwen_asr.o $(OBJ)/src/fish_voice.o $(OBJ)/src/supertonic.o: $(VOICE_CONFIG)

# Speech is standalone. Keep the server free of voice dependencies.
FISH_OBJECTS = $(OBJ)/src/qwen_asr.o $(OBJ)/src/supertonic.o $(OBJ)/src/fish_voice.o $(OBJ)/src/fish_model.o $(OBJ)/src/fish_audio.o $(OBJ)/src/fish_text.o
$(OBJ)/src/fish_audio.o: CPPFLAGS += -DACCELERATE_NEW_LAPACK
$(OBJ)/src/fish_gpu.o $(OBJ)/src/speech_main.o $(OBJ)/src/speech_chat.o $(OBJ)/src/speech_live.o: $(OBJ)/src/%.o: src/%.m mk/speech.mk | $(OBJ)/src
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(DEPFLAGS) -c $< -o $@

build/quench-speech: build/fish.metallib $(OBJ)/src/fish_gpu.o src/speech.plist $(OBJ)/src/speech_chat.o $(OBJ)/src/speech_live.o $(OBJ)/src/speech_main.o $(FISH_OBJECTS) $(TOKENIZER) $(CHECKPOINT) $(OBJ)/src/audio_io.o
	$(CC) $(LDFLAGS) -Wl,-sectcreate,__TEXT,__info_plist,src/speech.plist $(filter %.o,$^) $(JSON_LIBS) $(ORT_LIBS) -lcurl -framework Foundation -framework AVFoundation -framework Accelerate -framework Metal -o $@

$(OBJ)/tests/fish_test.o: CPPFLAGS += -DACCELERATE_NEW_LAPACK
build/fish_test: $(OBJ)/src/fish_gpu.o $(OBJ)/tests/fish_test.o $(OBJ)/src/fish_model.o $(TOKENIZER) $(CHECKPOINT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -framework Foundation -framework Accelerate -framework Metal -o $@

.PHONY: speech-test
speech-test: build/quench-speech build/fish_test build/speech_live_test build/speech_chat_test
	build/speech_chat_test
	build/speech_live_test
	$(PYTHON) tests/fish_test.py

build/fish.air: src/fish.metal mk/speech.mk | build
	$(METALC) -isysroot "$(MACOS_SDK)" -std=metal4.0 -mmacosx-version-min=26.2 -fmetal-math-mode=safe -fmodules-cache-path=build/module-cache $(DEPFLAGS) -c $< -o $@

build/fish.metallib: build/fish.air
	$(METALC) -isysroot "$(MACOS_SDK)" -o $@ $<

build/speech_chat_test: tests/speech_chat_test.m src/speech_chat.m src/speech_chat.h | build
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $< -framework Foundation -lcurl -o $@

build/speech_live_test: tests/speech_live_test.m src/speech_live.m src/speech_live.h src/speech_turn.h src/pcm_input.h | build
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $< -framework Foundation -framework AVFoundation -o $@

# Qwen3-TTS (mk/qwen3_tts_engine.mk) loads build/qwen3_tts.metallib from the
# server executable's directory.
build/quench_voice_lane.dylib: $(OBJ)/src/voice_engine.o $(OBJ)/src/fish_voice.o $(OBJ)/src/supertonic.o $(OBJ)/src/qwen_asr.o $(OBJ)/src/fish_audio.o $(OBJ)/src/fish_model.o $(OBJ)/src/qwen3_tts_lane.o $(QT_ENGINE) $(TOKENIZER) $(CHECKPOINT) build/qwen3_tts.metallib
	$(CC) $(LDFLAGS) -dynamiclib $(sort $(filter %.o,$^)) $(JSON_LIBS) $(ORT_LIBS) $(ORT_RPATH) -framework Foundation -framework Accelerate -framework Metal -o $@

build/voice_lane_test: $(OBJ)/tests/voice_lane_test.o | build/quench_voice_lane.dylib
	$(CC) $(LDFLAGS) $(OBJ)/tests/voice_lane_test.o -o $@

.PHONY: voice-lane-test
voice-lane-test: build/voice_lane_test build/quench_voice_lane.dylib build/qwen3_tts_config_test
	build/qwen3_tts_config_test build/qwen3_tts_fixture > /dev/null
	./build/voice_lane_test

# Run only in an exclusive GPU window with a real converted checkpoint.
build/fish_metal_test: $(OBJ)/tests/fish_metal_test.o $(OBJ)/src/fish_gpu.o $(OBJ)/src/fish_model.o $(TOKENIZER) $(CHECKPOINT) build/fish.metallib
	$(CC) $(LDFLAGS) $(filter %.o,$^) $(JSON_LIBS) -framework Foundation -framework Metal -o $@
