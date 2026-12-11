# ACE-Music pipeline (build/quench-music): caption and lyrics -> plan -> music
# codes (Qwen3.5 adapter with the loop sidecar, ACE stage heads, greedy or CPU
# sampling) -> DiT windows -> audio decoder -> WAV, on one stage session.
# Modules: src/ace_condition.* (plan YAML subset, DiT condition text),
# src/logit_sampler.* (CPU sampling over engine logits), src/ace_timeline.*
# (window schedule and the PCM timeline), plus the DiT, decoder and LM ones.
# Fragments load in name order: audio.mk and qwen35.mk come after this one, so
# their sources are named here (prerequisites expand when the rule is read).
ACE_MUSIC_SOURCES := $(sort $(ACE_DIT_SOURCES) $(ACE_HEAD_SOURCES) src/audio_dsp.c src/audio_io.c src/ace_decoder.c src/ace_condition.c src/logit_sampler.c)
ACE_MUSIC_HEADERS := $(sort $(ACE_DIT_HEADERS) $(ACE_HEAD_HEADERS) src/audio_dsp.h src/audio_io.h src/ace_decoder.h src/ace_condition.h src/logit_sampler.h)
ACE_MUSIC_ENGINE := src/qwen35_ops.c src/qwen35_config.c src/qwen35.c src/stage_session.c src/qwen35_ops.h src/qwen35.h src/stage_session.h

all: build/quench-music

build/quench-music: $(ENGINE_SOURCES) $(ACE_MUSIC_ENGINE) $(ACE_MUSIC_SOURCES) src/music_main.c $(ENGINE_HEADERS) $(ACE_MUSIC_HEADERS) | build
	$(AUDIO_CC) $(ENGINE_SOURCES) $(ACE_MUSIC_SOURCES) src/music_main.c $(JSON_LIBS) -o $@

# CPU: the plan subset and condition text against upstream (PyYAML, format_condition).
build/ace_condition_test.dylib: src/ace_condition.c src/ace_condition.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -Werror -dynamiclib src/ace_condition.c $(LDFLAGS) -o $@

ACE_MUSIC_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python
ACE_MUSIC_TMP ?= $(or $(TMPDIR),/tmp)/ace-music-test-$(notdir $(CURDIR))

.PHONY: ace-condition-test ace-music-test ace-music-gpu-test
ace-condition-test: build/ace_condition_test.dylib
	cd tests && $(ACE_MUSIC_PYTHON) ace_condition_test.py ../build/ace_condition_test.dylib

# CPU: quench-music --dry-run (prompt, plan, condition and music-prefix IDs)
# against upstream's contract, conditions and the checkpoint tokenizers
# (tokenizer files only).
ace-music-test: build/quench-music ace-condition-test ace-timeline-test
	$(ACE_MUSIC_PYTHON) tests/ace_music_test.py dry build "$(ACE_MUSIC_TMP)" --ace-model "$(ACE_MODEL)"

# GPU (tiny random fixtures, every process under tests/qwen35_gpu_guard.sh):
# the whole pipeline against the standalone tools and the upstream oracles.
ace-music-gpu-test: build/quench-music build/quench-dit build/quench-decode build/stages.metallib
	$(ACE_MUSIC_PYTHON) tests/ace_music_test.py gpu build "$(ACE_MUSIC_TMP)" --ace-model "$(ACE_MODEL)"
