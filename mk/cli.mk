# The everyday commands (src/cli.c) and the check that every option is documented.
.PHONY: cli-test options-doc-test
portable-test: cli-test options-doc-test
cli-test: build/quench
	$(PYTHON) tests/cli_test.py build/quench
options-doc-test:
	$(PYTHON) tests/options_doc_test.py
