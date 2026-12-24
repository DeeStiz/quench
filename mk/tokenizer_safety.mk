# Crafted tokenizer files and long unbroken text on synthetic models. The
# command line under test is built with AddressSanitizer and UBSan
# (mk/sanitize.mk), and the build fails where the compiler cannot link them.
.PHONY: tokenizer-safety-test tokenizer-rules-test tokenizer-reference-test
tokenizer-safety-test: $(SAN)/tokenizer_cli
	$(PYTHON) tests/tokenizer_safety_test.py $<

tokenizer-rules-test: build/tokenizer_cli
	$(PYTHON) tests/tokenizer_rules_test.py build/tokenizer_cli

# Every installed tokenizer.json against Hugging Face tokenizers.
tokenizer-reference-test: build/tokenizer_cli
	$(HOME)/.local/share/omlx-python315/0.8.5/bin/python tests/tokenizer_rules_test.py build/tokenizer_cli --reference \
	  $(patsubst %/config.json,%,$(wildcard $(HOME)/models/*/config.json $(HOME)/models/*/*/config.json))

portable-test: tokenizer-safety-test tokenizer-rules-test
