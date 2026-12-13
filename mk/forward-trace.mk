.PHONY: forward-trace-test
forward-trace-test:
	$(PYTHON) tests/check_forward_test.py

forward-test: forward-trace-test
