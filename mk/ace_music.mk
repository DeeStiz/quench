# ACE-Music pipeline (build/quench-music): caption and lyrics -> plan -> music
# codes (Qwen3.5 adapter with the loop sidecar, ACE stage heads, greedy or CPU
# sampling) -> DiT windows -> audio decoder -> WAV, on one stage session.
# Modules: src/ace_condition.* (plan YAML subset, DiT condition text),
# src/logit_sampler.* (CPU sampling over engine logits), src/ace_timeline.*
# (window schedule and the PCM timeline), plus the DiT, decoder and LM ones.
# Other fragments' object lists are named as $$(...): second expansion reads
# them after every fragment is loaded, whatever the load order.
ACE_MUSIC_SOURCES := src/ace_condition.c
ACE_MUSIC_OBJECTS = $(sort $(call qd_objects,$(ACE_MUSIC_SOURCES)) $(ACE_DIT_OBJECTS) $(ACE_HEAD_OBJECTS) $(AUDIO_OBJECTS))

all: build/quench-music

build/quench-music: $$(ENGINE_OBJECTS) $$(ACE_MUSIC_OBJECTS) $(OBJ)/src/music_main.o
	$(CC) $(LDFLAGS) $^ $(APPLE_LIBS) $(AUDIO_LIBS) $(JSON_LIBS) -o $@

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
ace-music-gpu-test: build/stream_cli build/ace_head_cli build/qwen35_cli build/quench-music build/quench-dit build/quench-decode build/stages.metallib
	$(ACE_MUSIC_PYTHON) tests/ace_music_test.py gpu build "$(ACE_MUSIC_TMP)" --ace-model "$(ACE_MODEL)"
