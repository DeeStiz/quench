# Long recordings in the server's transcription path. Neither test needs ONNX
# Runtime or a model: one checks where a recording is cut, the other runs the
# voice lane's own code with a stand-in recognizer.
build/speech_split_test: $(OBJ)/tests/speech_split_test.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/speech_split_test.o -lm -o $@

build/voice_asr_test: $(OBJ)/tests/voice_asr_test.o Makefile | build
	$(CC) $(LDFLAGS) $(OBJ)/tests/voice_asr_test.o -lm -lpthread -o $@

.PHONY: speech-split-test voice-asr-test
speech-split-test: build/speech_split_test
	build/speech_split_test

voice-asr-test: build/voice_asr_test
	build/voice_asr_test

portable-test: speech-split-test voice-asr-test
