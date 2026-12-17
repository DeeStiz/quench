# Qwen3-TTS config parsing, tensor layout and loader over a tiny synthetic
# checkpoint it writes (no GPU, no model); pass a real checkpoint directory
# as a second argument to check its layout too (docs/qwen3-tts.md).
# The portable suite (make test, on Linux) builds and runs it, so this file
# is listed in mk/portable-files.
build/qwen3_tts_config_test: $(OBJ)/tests/qwen3_tts_config_test.o $(OBJ)/src/qwen3_tts_config.o $(CHECKPOINT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -o $@

.PHONY: qwen3-tts-config-test
qwen3-tts-config-test: build/qwen3_tts_config_test build/quench
	build/qwen3_tts_config_test build/qwen3_tts_fixture $(MODEL)
	build/quench check build/qwen3_tts_fixture --memory-gib 16
