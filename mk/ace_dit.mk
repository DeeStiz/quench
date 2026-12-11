# ACE-Music DiT (src/ace_dit.*, build/quench-dit): text encoders, music-code
# conditioning, the bidirectional hybrid tower with its refiner and the window
# sampler, on the reusable Qwen3.5 ops (src/qwen35_ops.*) and the flow solver
# (src/flow.*). Not in ENGINE_SOURCES: only quench-dit links it.
ACE_DIT_SOURCES := src/ace_dit.c src/flow.c src/ace_timeline.c src/tokenizer.c
ACE_DIT_HEADERS := src/ace_dit.h src/flow.h src/ace_timeline.h src/tokenizer.h src/unicode_tables.h src/unicode_case.h
ACE_DIT_CC = $(CC) -std=c23 -O2 -Wall -Wextra -Werror -fobjc-arc $(JSON_CFLAGS) -framework Foundation -framework Metal

all: build/quench-dit

build/quench-dit: $(ENGINE_SOURCES) $(ACE_DIT_SOURCES) src/dit_main.c $(ENGINE_HEADERS) $(ACE_DIT_HEADERS) | build
	$(ACE_DIT_CC) $(ENGINE_SOURCES) $(ACE_DIT_SOURCES) src/dit_main.c $(JSON_LIBS) -o $@

ACE_DIT_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python
ACE_DIT_REF ?= $(HOME)/Worktrees/ace-music-ref
ACE_DIT_MODEL ?= $(HOME)/models/ACE-Music-V1-Flash/dit
ACE_DIT_TMP ?= $(or $(TMPDIR),/tmp)/ace-dit-test

# CPU only: quench-dit --check on synthetic and damaged headers, and on the real
# checkpoint's headers when present (JSON headers only, no payloads).
.PHONY: ace-dit-test ace-dit-gpu-test
ace-dit-test: build/quench-dit
	$(ACE_DIT_PYTHON) tests/ace_dit_manifest_test.py build/quench-dit "$(ACE_DIT_TMP)" $(wildcard $(ACE_DIT_MODEL))

# GPU (synthetic weights, through tests/qwen35_gpu_guard.sh): the upstream MLX
# oracle on the CPU (BF16 and float32), then quench-dit against it, then the
# latent through quench-decode, then every tower block alone on identical
# inputs (per-block rounding gate).
ace-dit-gpu-test: build/quench-dit build/quench-decode build/stages.metallib
	$(ACE_DIT_PYTHON) tests/ace_dit_reference.py --ref "$(ACE_DIT_REF)" --out "$(ACE_DIT_TMP)/oracle"
	$(ACE_DIT_PYTHON) tests/ace_dit_parity_test.py "$(ACE_DIT_TMP)/oracle" build --ref "$(ACE_DIT_REF)"
	$(ACE_DIT_PYTHON) tests/ace_dit_layers_test.py "$(ACE_DIT_TMP)/oracle" build --ref "$(ACE_DIT_REF)" --out "$(ACE_DIT_TMP)/layers.json"
