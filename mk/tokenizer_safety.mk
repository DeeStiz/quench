# Crafted tokenizer files and long unbroken text on synthetic models. The
# command line under test is built with AddressSanitizer and UBSan, or without
# them where the compiler cannot link them.
TOKENIZER_CHECKED := tests/tokenizer_cli.c $(TOKENIZER_SOURCES)
build/tokenizer_cli_checked: $(TOKENIZER_CHECKED) src/model_family.h src/tokenizer.h src/tokenizer_internal.h src/unicode_tables.h src/unicode_case.h Makefile mk/tokenizer_safety.mk | build
	$(CC) $(CPPFLAGS) $(STRICT) -g -fsanitize=address,undefined -fno-sanitize-recover=all $(JSON_CFLAGS) $(TOKENIZER_CHECKED) $(LDFLAGS) $(JSON_LIBS) -lm -o $@ || \
	$(CC) $(CPPFLAGS) $(STRICT) $(JSON_CFLAGS) $(TOKENIZER_CHECKED) $(LDFLAGS) $(JSON_LIBS) -lm -o $@

.PHONY: tokenizer-safety-test tokenizer-rules-test tokenizer-reference-test
tokenizer-safety-test: build/tokenizer_cli_checked
	$(PYTHON) tests/tokenizer_safety_test.py build/tokenizer_cli_checked

tokenizer-rules-test: build/tokenizer_cli
	$(PYTHON) tests/tokenizer_rules_test.py build/tokenizer_cli

# Every installed tokenizer.json against Hugging Face tokenizers.
tokenizer-reference-test: build/tokenizer_cli
	$(HOME)/.local/share/omlx-python315/0.8.5/bin/python tests/tokenizer_rules_test.py build/tokenizer_cli --reference \
	  $(patsubst %/config.json,%,$(wildcard $(HOME)/models/*/config.json $(HOME)/models/*/*/config.json))

portable-test: tokenizer-safety-test tokenizer-rules-test
