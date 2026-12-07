CC = clang
PYTHON ?= python3.15
CPPFLAGS += -Iinclude
CFLAGS += -std=c23 -Wall -Wextra -Wconversion -O2
JSON_CFLAGS = $(shell pkg-config --cflags jansson)
JSON_LIBS = $(shell pkg-config --libs jansson)

.PHONY: all test
all: build/runner

build/runner: src/inspect.c | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(JSON_CFLAGS) $< $(LDFLAGS) $(JSON_LIBS) -o $@

build/stdbit_test: tests/stdbit_test.c include/stdbit.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) -o $@

build:
	mkdir -p $@

test: build/runner build/stdbit_test
	build/stdbit_test
	$(PYTHON) tests/inspect_test.py build/runner
	$(PYTHON) tests/tool_timing_test.py

# Override METALC when the optional Metal component is mounted outside xcrun's path.
METALC ?= xcrun -sdk macosx metal
MACOS_SDK = $(shell xcrun -sdk macosx --show-sdk-path)

.PHONY: router-probe
router-probe: build/router_gate build/router.metallib

build/router_gate: src/router_gate.m | build
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal $< -o $@

build/router.air: src/router.metal | build
	$(METALC) -isysroot "$(MACOS_SDK)" -std=metal4.0 -mmacosx-version-min=26.2 -fmodules-cache-path=build/module-cache -c $< -o $@

build/router.metallib: build/router.air
	$(METALC) -isysroot "$(MACOS_SDK)" -o $@ $<
