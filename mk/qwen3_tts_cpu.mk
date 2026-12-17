# Qwen3-TTS CPU stages (docs/qwen3-tts.md, "Stage c (CPU)"): tokenizer,
# prompt rows, speaker encoder and codec decoder on Accelerate. No GPU.
QT_CPU_SOURCES := src/qwen3_tts_text.c src/qwen3_tts_speaker.c src/qwen3_tts_codec.c
QT_CPU := $(addprefix $(OBJ)/,$(addsuffix .o,$(basename $(QT_CPU_SOURCES)))) \
  $(OBJ)/src/qwen3_tts_config.o $(TOKENIZER) $(CHECKPOINT)
$(addprefix $(OBJ)/,$(addsuffix .o,$(basename $(QT_CPU_SOURCES)))) $(OBJ)/tests/qwen3_tts_cpu_test.o: \
  CPPFLAGS += -DACCELERATE_NEW_LAPACK

build/qwen3_tts_cpu_test: $(OBJ)/tests/qwen3_tts_cpu_test.o $(QT_CPU)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -framework Accelerate -o $@

# Model-free unit checks always; with MODEL (a Qwen3-TTS checkpoint) and
# QT_REF (a tools/qwen3_tts_reference.py dump) every stage against the dump.
QT_REF ?=
QT_WAV ?=
.PHONY: qwen3-tts-cpu-test
qwen3-tts-cpu-test: build/qwen3_tts_cpu_test
	build/qwen3_tts_cpu_test $(if $(and $(MODEL),$(QT_REF)),$(MODEL) $(QT_REF) --tokens tests/qwen3_tts_tokens.json $(if $(QT_WAV),--wav $(QT_WAV)))
