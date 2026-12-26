# Qwen4's experts in GGUF's Q3_K and Q2_K and in PRQ against the engine's 4-bit kernels
# (docs/experiments.md, "3-bit GGUF experts" and "PRQ weights"). A trial, not wired into the engine.
# This only builds it. Run it from the root in an exclusive GPU window:
#   quench-build gpu --consumers-paused -- build/gguf_experts LIBGGML_BASE
ifeq ($(shell uname -s),Darwin)
build/gguf_experts.air: tools/gguf_experts.metal src/staged.metal mk/gguf_experts.mk | build
	$(call compile_stage,metal4.0,$(MACOS_MIN))

build/gguf_experts.metallib: build/gguf_experts.air
	$(call link_shaders,$(MACOS_MIN)) $<

build/gguf_experts: tools/gguf_experts.m build/gguf_experts.metallib build/stages.metallib
	$(CC) -O2 -fobjc-arc -Wall -Wextra -framework Foundation -framework Metal $< -o $@
endif
