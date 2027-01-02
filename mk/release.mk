# Version and release text checks (portable), and self-contained macOS release archives (packaging/README.md).
.PHONY: version-test release-files-test release

portable-test: version-test release-files-test

version-test: build/quench
	$(PYTHON) tests/version_test.py build/quench

release-files-test:
	$(PYTHON) tests/release_files_test.py

RELEASE_NAME := quench-v$(QUENCH_VERSION)-macos-arm64
RELEASE_DIR := build/release/$(RELEASE_NAME)
RELEASE_TARBALL := build/release/$(RELEASE_NAME).tar.gz
RELEASE_SHA256 := $(RELEASE_TARBALL).sha256
RELEASE_BINS := build/quench build/quench-generate build/quench-server build/quench-tune build/quench-decision
# The optional calibration command and its imports. The formula installs the
# same tree under libexec, keeping tools/ next to the native executable.
RELEASE_CALIBRATION := tools/calibrate_coding.py tools/repair_bench.py tools/repair_tasks.py \
    tools/reasoning_bench.py tools/eval_tasks.py tools/memory_probe.py
RELEASE_STATIC_JANSSON ?= 1
RELEASE_METAL41 ?= 0

# The main library and the ones the engine falls back to, all rebuilt and checked.
RELEASE_LIBRARIES := build/stages.metallib build/stages-portable.metallib build/stages-mma.metallib build/stages-linear.metallib
RELEASE_METALLIBS := $(RELEASE_LIBRARIES) $(if $(filter 1,$(RELEASE_METAL41)),build/metal41/stages.metallib)
# 1 builds an archive from uncommitted changes, whose programs report -dirty.
RELEASE_ALLOW_DIRTY ?= 0

release:
	$(if $(filter 1,$(RELEASE_ALLOW_DIRTY)),,@$(PYTHON) tools/release_files.py clean)
	@if [ "$$(uname -s)" != "Darwin" ] || [ "$$(uname -m)" != "arm64" ]; then \
		echo "make release requires Apple Silicon macOS (Darwin arm64)" >&2; \
		exit 1; \
	fi
	@json_libs='$(JSON_LIBS)'; \
	if [ '$(RELEASE_STATIC_JANSSON)' = '1' ]; then \
		libdir="$$(pkg-config --variable=libdir jansson 2>/dev/null || true)"; \
		static_lib="$$libdir/libjansson.a"; \
		if [ ! -f "$$static_lib" ]; then \
			echo "missing static libjansson.a at $$static_lib (set RELEASE_STATIC_JANSSON=0 to link dynamically)" >&2; \
			exit 1; \
		fi; \
		json_libs="$$static_lib"; \
	fi; \
	rm -f $(RELEASE_BINS) $(VERSION_OBJECTS) $(RELEASE_METALLIBS); \
	$(MAKE) QUENCH_ROUTED=1 JSON_LIBS="$$json_libs" $(RELEASE_BINS) $(RELEASE_METALLIBS)
	@rm -rf "$(RELEASE_DIR)" "$(RELEASE_TARBALL)" "$(RELEASE_SHA256)"
	@mkdir -p "$(RELEASE_DIR)/docs/assets" "$(RELEASE_DIR)/tools"
	@cp $(RELEASE_BINS) $(RELEASE_LIBRARIES) VERSION LICENSE THIRD_PARTY_NOTICES.md "$(RELEASE_DIR)/"
	@cp $(RELEASE_CALIBRATION) "$(RELEASE_DIR)/tools/"
	@$(PYTHON) tools/release_files.py readme "$(RELEASE_DIR)/README.md"
	@cp docs/assets/quench-logo-dark.svg docs/assets/quench-logo-light.svg docs/assets/quench-mark.svg docs/assets/quench-icon-1024.png docs/assets/quench-run.svg "$(RELEASE_DIR)/docs/assets/"
	@if [ '$(RELEASE_METAL41)' = '1' ]; then \
		mkdir -p "$(RELEASE_DIR)/metal41"; \
		cp build/metal41/stages.metallib "$(RELEASE_DIR)/metal41/"; \
	fi
	@$(PYTHON) tests/shader_version_test.py $(MACOS_MIN) $(patsubst build/%,"$(RELEASE_DIR)/%",$(RELEASE_LIBRARIES))
	@$(PYTHON) tests/version_test.py \
		"$(RELEASE_DIR)/quench" \
		"$(RELEASE_DIR)/quench-generate" \
		"$(RELEASE_DIR)/quench-server" \
		"$(RELEASE_DIR)/quench-tune" \
		"$(RELEASE_DIR)/quench-decision"
	@for bin in quench quench-generate quench-server quench-tune quench-decision; do \
		minos="$$(otool -l "$(RELEASE_DIR)/$$bin" | awk '/LC_BUILD_VERSION/{f=1} f && /minos /{print $$2; exit}')"; \
		if [ "$$minos" != "$(MACOS_MIN)" ]; then \
			echo "release binary $$bin has macOS minos '$$minos' (expected $(MACOS_MIN))" >&2; \
			exit 1; \
		fi; \
	done
	@if [ '$(RELEASE_STATIC_JANSSON)' = '1' ]; then \
		for bin in quench quench-generate quench-server quench-tune quench-decision; do \
			bad="$$(otool -L "$(RELEASE_DIR)/$$bin" | tail -n +2 | awk '{print $$1}' | grep -Ev '^(/System/Library/|/usr/lib/)' || true)"; \
			if [ -n "$$bad" ]; then \
				echo "release binary $$bin has non-system dynamic dependencies:" >&2; \
				echo "$$bad" >&2; \
				exit 1; \
			fi; \
		done; \
	fi
	@COPYFILE_DISABLE=1 /usr/bin/tar --uid 0 --gid 0 --uname root --gname wheel \
		-czf "$(RELEASE_TARBALL)" -C build/release "$(RELEASE_NAME)"
	@(cd build/release && shasum -a 256 "$(RELEASE_NAME).tar.gz" > "$(RELEASE_NAME).tar.gz.sha256")
	@sha256="$$(cut -d' ' -f1 "$(RELEASE_SHA256)")"; \
	$(PYTHON) tools/release_files.py formula "$$sha256" build/release/quench.rb && \
	$(PYTHON) tools/release_files.py notes "$$sha256" "$(QUENCH_GIT_SHA)" build/release/notes.md
	@cat "$(RELEASE_SHA256)"
