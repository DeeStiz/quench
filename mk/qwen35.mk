# Qwen3.5 hybrid language model (QD_ARCH_QWEN35) with the optional ACE-Music
# loop sidecar: reusable op kernels (src/qwen35_ops.*), config and manifest
# (src/qwen35_config.c) and the adapter (src/qwen35.c).

# Config, loop sidecar and every tensor role against the safetensors headers
# (CPU only: no Metal, no tensor payloads). QWEN35_MODEL defaults to the
# pinned ACE-Music LM.
QWEN35_MODEL ?= $(HOME)/models/ACE-Music-V1-Flash/lm
build/qwen35_manifest_cli: tests/qwen35_manifest_cli.c src/qwen35_config.c src/qwen35.h | build
	$(CC) -std=c23 -O2 -Wall -Wextra -Werror $(CPPFLAGS) $(JSON_CFLAGS) tests/qwen35_manifest_cli.c src/qwen35_config.c $(JSON_LIBS) -o $@

.PHONY: qwen35-manifest
qwen35-manifest: build/qwen35_manifest_cli
	build/qwen35_manifest_cli "$(QWEN35_MODEL)"

