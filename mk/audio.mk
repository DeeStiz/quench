# Audio: generic DSP kernels and inverse STFT (src/audio_dsp.*), the WAV
# writer (src/audio_io.*) and the ACE-Music audio decoder (src/ace_decoder.*,
# build/quench-decode). The audio sources are not in ENGINE_SOURCES: they link
# Accelerate (vDSP inverse FFT), which the text-only binaries do not need.
# Binaries that host the decoder add $(AUDIO_SOURCES) and $(AUDIO_LIBS).
STAGE_AIR += build/audio_dsp.air
AUDIO_SOURCES := src/audio_dsp.c src/audio_io.c src/ace_decoder.c
AUDIO_HEADERS := src/audio_dsp.h src/audio_io.h src/ace_decoder.h
AUDIO_LIBS := -framework Accelerate
AUDIO_CC = $(CC) -std=c23 -O2 -Wall -Wextra -Werror -fobjc-arc $(JSON_CFLAGS) -framework Foundation -framework Metal $(AUDIO_LIBS)

all: build/quench-decode

# Latent [frames, 128] (.npy or raw F32) -> 48 kHz stereo WAV.
build/quench-decode: $(ENGINE_SOURCES) $(AUDIO_SOURCES) src/decode_main.c $(ENGINE_HEADERS) $(AUDIO_HEADERS) | build
	$(AUDIO_CC) $(ENGINE_SOURCES) $(AUDIO_SOURCES) src/decode_main.c $(JSON_LIBS) -o $@

# The runtime plus the audio modules, for the ctypes tests.
build/audio.dylib: $(ENGINE_SOURCES) $(AUDIO_SOURCES) $(ENGINE_HEADERS) $(AUDIO_HEADERS) | build
	$(AUDIO_CC) -dynamiclib $(ENGINE_SOURCES) $(AUDIO_SOURCES) $(JSON_LIBS) -o $@

# Tests need numpy and scipy (the GPU parity test also MLX); the oracle is the
# upstream ACE-Music checkout, never imported by the engine.
AUDIO_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python
ACE_MUSIC_REF ?= $(HOME)/Worktrees/ace-music-ref
# The real decoder's headers are checked when present (JSON headers only).
ACE_DECODER ?= $(HOME)/models/ACE-Music-V1-Flash/decoder

# CPU only: kernel signature table against audio_dsp.metal, inverse STFT
# against NumPy, WAV writer round trips, the decoder graph replayed in NumPy
# against upstream's MLX decoder (CPU device, synthetic weights), and the
# tensor manifest against synthetic and real safetensors headers.
.PHONY: audio-test audio-gpu-test
audio-test: build/audio.dylib
	$(AUDIO_PYTHON) tests/audio_dsp_test.py build/audio.dylib cpu
	$(AUDIO_PYTHON) tests/audio_io_test.py build/audio.dylib
	work=$$(mktemp -d "$${TMPDIR:-/tmp}/ace-audio.XXXXXX") && \
	$(AUDIO_PYTHON) tests/audio_ace_reference.py --ref "$(ACE_MUSIC_REF)" --out "$$work" && \
	$(AUDIO_PYTHON) tests/audio_ace_graph_check.py "$$work" && \
	$(AUDIO_PYTHON) tests/audio_ace_manifest_test.py build/audio.dylib "$$work" $(wildcard $(ACE_DECODER))

# GPU (MB-sized synthetic buffers, no checkpoint): kernels against NumPy, then
# the decoder against upstream's MLX decoder on random small-width weights.
audio-gpu-test: build/audio.dylib build/quench-decode build/stages.metallib
	$(AUDIO_PYTHON) tests/audio_dsp_test.py build/audio.dylib gpu build/stages.metallib
	$(AUDIO_PYTHON) tests/audio_ace_parity_test.py --ref "$(ACE_MUSIC_REF)" --decode build/quench-decode --metallib build/stages.metallib
