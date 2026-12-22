# Crafted tokenizer files and long unbroken text on synthetic models. The
# command line under test is built with AddressSanitizer and UBSan, or without
# them where the compiler cannot link them.
TOKENIZER_CHECKED := tests/tokenizer_cli.c $(TOKENIZER_SOURCES)
build/tokenizer_cli_checked: $(TOKENIZER_CHECKED) src/model_family.h src/tokenizer.h src/tokenizer_internal.h src/unicode_tables.h src/unicode_case.h Makefile mk/tokenizer_safety.mk | build
	$(CC) $(CPPFLAGS) $(STRICT) -g -fsanitize=address,undefined -fno-sanitize-recover=all $(JSON_CFLAGS) $(TOKENIZER_CHECKED) $(LDFLAGS) $(JSON_LIBS) -lm -o $@ || \
	$(CC) $(CPPFLAGS) $(STRICT) $(JSON_CFLAGS) $(TOKENIZER_CHECKED) $(LDFLAGS) $(JSON_LIBS) -lm -o $@

.PHONY: tokenizer-safety-test
tokenizer-safety-test: build/tokenizer_cli_checked
	$(PYTHON) tests/tokenizer_safety_test.py build/tokenizer_cli_checked

portable-test: tokenizer-safety-test
