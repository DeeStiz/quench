# Native, one-turn speech CLI. The standalone Fish path runs on CPU.
FISH_OBJECTS = $(OBJ)/src/fish_model.o $(OBJ)/src/fish_audio.o $(OBJ)/src/fish_text.o
$(OBJ)/src/fish_audio.o: CPPFLAGS += -DACCELERATE_NEW_LAPACK
$(OBJ)/src/speech_main.o: src/speech_main.m mk/speech.mk | $(OBJ)/src
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(DEPFLAGS) -c $< -o $@

build/quench-speech: $(OBJ)/src/speech_main.o $(FISH_OBJECTS) $(OBJ)/src/tokenizer.o $(CHECKPOINT) $(OBJ)/src/audio_io.o
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lcurl -framework Foundation -framework AVFoundation -framework Accelerate -o $@

$(OBJ)/tests/fish_test.o: CPPFLAGS += -DACCELERATE_NEW_LAPACK
build/fish_test: $(OBJ)/tests/fish_test.o $(OBJ)/src/fish_model.o $(OBJ)/src/tokenizer.o $(CHECKPOINT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -framework Accelerate -o $@

.PHONY: speech-test
speech-test: build/quench-speech build/fish_test
	$(PYTHON) tests/fish_test.py
