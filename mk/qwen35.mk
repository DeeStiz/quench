# Qwen3.5 hybrid language model (QD_ARCH_QWEN35) with the optional ACE-Music
# loop sidecar: reusable op kernels (src/layer_ops.*), config and manifest
# (src/qwen35_config.c), the forward graph builder (src/qwen35_forward.c, no
# Metal: quench check runs it too) and the adapter (src/qwen35.c).
# src/stage_session.c is the shared stage device several components borrow
# (qd_engine_open_in_session); adapter.c refers to it, so every engine binary
# links it.
ENGINE_SOURCES += src/layer_ops.c src/step_ops.c src/qwen35_config.c src/qwen35_forward.c src/qwen35.c src/stage_session.c
STAGE_AIR += build/layer_ops.air build/step_ops.air build/layer_prefill.air

# Config, loop sidecar and every tensor role against the safetensors headers
# (CPU only: no Metal, no tensor payloads). QWEN35_MODEL defaults to the
# pinned ACE-Music LM.
QWEN35_MODEL ?= $(HOME)/models/ACE-Music-V1-Flash/lm
build/qwen35_manifest_cli: $(OBJ)/tests/qwen35_manifest_cli.o $(OBJ)/src/qwen35_config.o $(OBJ)/src/affine_format.o $(OBJ)/src/decode_graph.o $(CHECKPOINT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: qwen35-manifest
qwen35-manifest: build/qwen35_manifest_cli
	build/qwen35_manifest_cli "$(QWEN35_MODEL)"

# Per-op GPU parity on MB-sized synthetic buffers against MLX (CPU device).
QWEN35_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python
# Per worktree, so parallel worktrees do not overwrite each other's fixtures.
QWEN35_TMP ?= $(or $(TMPDIR),/tmp)/qwen35-test-$(notdir $(CURDIR))
build/qwen35_cli: $$(ENGINE_OBJECTS) $(OBJ)/tests/qwen35_cli.o
	$(CC) $(LDFLAGS) $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

# Kernel signature table against src/layer_ops.metal (no GPU).
.PHONY: qwen35-signature-test qwen35-ops-test qwen35-parity-test qwen35-session-test qwen35-rows-test
qwen35-signature-test: build/stage_device.dylib
	$(QWEN35_PYTHON) tests/qwen35_signature_test.py build/stage_device.dylib

qwen35-ops-test: build/stage_device.dylib build/stages.metallib
	$(QWEN35_PYTHON) tests/qwen35_ops_reference.py "$(QWEN35_TMP)/ops"
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_ops_test.py "$(QWEN35_TMP)/ops" build/stage_device.dylib build/stages.metallib

# The many-row projection kernels against the row kernels, bit for bit (GPU,
# synthetic buffers at real Qwen3.5 and NemoChonk shapes).
qwen35-rows-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_rows_test.py build/stage_device.dylib build/stages.metallib

# The matrix-unit prefill kernels against float64, with the row kernels' error
# as the yardstick (GPU, synthetic).
.PHONY: qwen35-prefill-test qwen35-prefill-accuracy
qwen35-prefill-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_prefill_test.py build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_dense_tiles_test.py build/stage_device.dylib build/stages.metallib

# Real checkpoint: matrix-unit prefill, whole and split, against the row
# kernels (near ties and prompt-end KL).
qwen35-prefill-accuracy: build/qwen35_cli build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_prefill_accuracy.py "$(QWEN35_MODEL)"

# The decode kernels against float64 with the row kernels' error as the
# yardstick, and blocks against one-row steps bit for bit (GPU, synthetic).
.PHONY: qwen35-step-test qwen35-decode-accuracy
qwen35-step-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_step_test.py build/stage_device.dylib build/stages.metallib

# Real checkpoint: the decode kernels against the row kernels (near ties and
# mean KL), and copied drafts against plain decoding.
qwen35-decode-accuracy: build/qwen35_cli build/quench-generate build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_decode_accuracy.py "$(QWEN35_MODEL)"

# The opt-in NVFP4 KV append and attention kernels against a numpy encoder and
# float64 attention, and chunks against one-row steps (GPU, synthetic).
.PHONY: qwen35-nvfp4-test
qwen35-nvfp4-test: build/stage_device.dylib build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_nvfp4_test.py build/stage_device.dylib build/stages.metallib

# Whole-model parity on tiny synthetic checkpoints: Quench's outputs (GPU, short,
# under the GPU guard), then the gates against a float32 oracle (CPU), with the
# ACE stage heads from the pinned tokenizer (tokenizer files only).
qwen35-parity-test: build/quench-server build/qwen35_cli build/quench-generate build/stages.metallib build/ace_head_cli
	$(QWEN35_PYTHON) tests/qwen35_reference.py "$(QWEN35_TMP)/model"
	build/ace_head_cli "$(ACE_MODEL)/lm" 280845 > "$(QWEN35_TMP)/ace_heads.json"
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_parity_test.py run "$(QWEN35_TMP)/model" build "$(QWEN35_TMP)/parity" --ace-heads "$(QWEN35_TMP)/ace_heads.json"
	$(QWEN35_PYTHON) tests/qwen35_parity_test.py check "$(QWEN35_TMP)/model" "$(QWEN35_TMP)/parity" --ace-ref "$(ACE_MUSIC_REF)"
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_parity_test.py run "$(QWEN35_TMP)/model" build "$(QWEN35_TMP)/parity-matrix" --route matrix
	$(QWEN35_PYTHON) tests/qwen35_parity_test.py check "$(QWEN35_TMP)/model" "$(QWEN35_TMP)/parity-matrix" --ace-ref "$(ACE_MUSIC_REF)" --route matrix
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_affine_test.py "$(QWEN35_TMP)/model/plain"
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_server_test.py "$(QWEN35_TMP)/model/ace" "$(ACE_MODEL)/lm"

# Opt-in real checkpoint control. Requires a single-file plain affine model.
.PHONY: qwen35-checkpoint-test
qwen35-checkpoint-test: build/qwen35_cli build/quench-server build/stages.metallib
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_checkpoint_test.py "$(QWEN35_MODEL)"
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_server_test.py "$(QWEN35_MODEL)" "$(QWEN35_MODEL)" --trained

.PHONY: qwen35-chat-test
qwen35-chat-test: build/chat_cli
	$(QWEN35_PYTHON) tests/qwen35_chat_test.py "$(ACE_MODEL)/lm"

# Pinned Dust checkpoint, host-only manifest and tokenizer checks.
DUST_MODEL ?= $(HOME)/models/dust-research-v1-9b
.PHONY: dust-chat-test
dust-chat-test: build/chat_cli build/qwen35_manifest_cli build/quench
	$(QWEN35_PYTHON) tests/dust_chat_test.py "$(DUST_MODEL)"

# Sabi-Noema 1.5 requires the full text checkpoint and its unmodified router.
SABI_MODEL ?= $(HOME)/models/Sabi-Noema-1.5-MLX-4bit
.PHONY: sabi-test sabi-gpu-test
sabi-test: build/quench build/chat_cli build/qwen35_manifest_cli build/stage_device.dylib
	$(QWEN35_PYTHON) tests/sabi_loopres_test.py "$(SABI_MODEL)"

sabi-gpu-test: build/quench-server build/stages.metallib build/stage_device.dylib build/qwen35_cli build/chat_cli
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/sabi_loopres_test.py "$(SABI_MODEL)" --metal
	sh tests/qwen35_gpu_guard.sh $(QWEN35_PYTHON) tests/qwen35_server_test.py "$(SABI_MODEL)" "$(SABI_MODEL)" --trained

# Two Qwen3.5 engines and the audio decoder borrowing one stage session
# (GPU, short; tiny synthetic checkpoints from the parity fixture).
build/qwen35_session_cli: $$(ENGINE_OBJECTS) $$(AUDIO_OBJECTS) $(OBJ)/tests/qwen35_session_cli.o
	$(CC) $(LDFLAGS) $^ $(APPLE_LIBS) $(AUDIO_LIBS) $(JSON_LIBS) -o $@

qwen35-session-test: build/qwen35_session_cli build/stages.metallib
	$(QWEN35_PYTHON) tests/qwen35_reference.py "$(QWEN35_TMP)/session-model" --ace-vocab 0
	$(QWEN35_PYTHON) tests/qwen35_session_test.py "$(QWEN35_TMP)/session-model" "$(QWEN35_TMP)/session" build
