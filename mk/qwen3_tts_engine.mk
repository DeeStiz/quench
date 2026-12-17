# Qwen3-TTS end to end (docs/qwen3-tts.md): Metal talker (mk/qwen3_tts.mk),
# CPU stages (mk/qwen3_tts_cpu.mk) and the quench-tts command.
QT_ENGINE := $(OBJ)/src/qwen3_tts_engine.o $(OBJ)/src/qwen3_tts_gpu.o $(QT_CPU) $(OBJ)/src/audio_io.o

build/quench-tts: $(OBJ)/src/qwen3_tts_main.o $(QT_ENGINE) build/qwen3_tts.metallib
	$(CC) $(LDFLAGS) $(filter %.o,$^) $(JSON_LIBS) -lm -framework Foundation -framework Metal -framework Accelerate -o $@
