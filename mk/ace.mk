# CPU modules and optional ACE checkpoint/test tools. No engine linkage yet.
ACE_MODEL ?= $(HOME)/models/ACE-Music-V1-Flash
# The reference environment (numpy, tokenizers, PyYAML, MLX), like the other
# ACE fragments: the build router sets PYTHON to its own interpreter.
ACE_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python
# macOS NFC for the HF Qwen tokenizers (the original tokenizer paths do not
# use it); src/tokenizer.c calls CoreFoundation only on Apple platforms.
ifeq ($(shell uname -s),Darwin)
JSON_LIBS += -framework CoreFoundation
endif

.PHONY: ace-flow-test ace-timeline-test ace-tokenizer-test ace-contract-test ace-manifest ace-manifest-test ace-test
build/flow_test.dylib: src/flow.c src/flow.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -Werror -dynamiclib $< $(LDFLAGS) -o $@

build/ace_timeline_test.dylib: src/ace_timeline.c src/ace_timeline.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -Werror -dynamiclib $< $(LDFLAGS) -o $@

build/flow_unit: tests/flow_unit.c src/flow.c src/flow.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -Werror tests/flow_unit.c src/flow.c $(LDFLAGS) -o $@

ace-flow-test: build/flow_test.dylib build/flow_unit
	build/flow_unit
	$(ACE_PYTHON) tests/ace_flow_test.py $<

ace-timeline-test: build/ace_timeline_test.dylib
	$(ACE_PYTHON) tests/ace_timeline_test.py $<

build/ace_contract_test.dylib: src/ace_contract.c src/ace_contract.h src/ace_timeline.h $(TOKENIZER_SOURCES) src/model_family.h src/tokenizer.h src/tokenizer_internal.h src/unicode_tables.h src/unicode_case.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -Werror $(JSON_CFLAGS) -dynamiclib src/ace_contract.c $(TOKENIZER_SOURCES) $(LDFLAGS) $(JSON_LIBS) -o $@

ace-contract-test: build/ace_contract_test.dylib
	$(ACE_PYTHON) tests/ace_contract_test.py $< "$(ACE_MODEL)"

ace-tokenizer-test: build/tokenizer_cli
	$(ACE_PYTHON) tests/ace_tokenizer_test.py "$(ACE_MODEL)" $<

build/ace_manifest_cli: src/ace_manifest_cli.c src/ace_contract.h src/ace_timeline.h src/tokenizer.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -Werror $(JSON_CFLAGS) $< $(LDFLAGS) $(JSON_LIBS) -o $@

ace-manifest: build/ace_manifest_cli
	$< "$(ACE_MODEL)"

ace-manifest-test: build/ace_manifest_cli
	$(ACE_PYTHON) tests/ace_manifest_test.py $< "$(ACE_MODEL)"

ace-test: ace-flow-test ace-timeline-test ace-contract-test ace-tokenizer-test ace-manifest-test
