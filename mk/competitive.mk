.PHONY: competitive-bench-test
portable-test: competitive-bench-test
competitive-bench-test:
	$(PYTHON) tests/competitive_report_test.py
	$(PYTHON) tests/llama_cpp_compare_test.py
	$(PYTHON) tests/competitive_bench_test.py
	$(PYTHON) tests/stream_compare_test.py
