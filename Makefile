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
