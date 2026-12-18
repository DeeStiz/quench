# NemoChonk converter (docs/nemochonk.md#converter-core): requantises the
# consolidated checkpoint into the KS-33mg format the Metal kernels read
# (tools/nemochonk_convert.py; numpy and the standard library only).

# Model-free acceptance tests of the core: affine rules, packing, MXFP4, the
# allocation knapsack and the aligned safetensors writer (portable-test; this
# file is in mk/portable-files).
.PHONY: nemochonk-convert-test nemochonk-convert nemochonk-convert-verify
nemochonk-convert-test:
	$(PYTHON) -I tests/nemochonk_convert_test.py
	$(PYTHON) -I tests/nemochonk_convert_cli_test.py
portable-test: nemochonk-convert-test

# The conversion itself (Mac, where the checkpoint lives; about 15 minutes with
# two worker processes, reads about 50 GiB and writes 34 GiB). Resumable: a
# rerun skips finished shards. Verify reads samples back against the source.
NEMOCHONK_ALLOC ?= tools/nemochonk_alloc_ks33mg.json
NEMOCHONK_CONVERTED ?= $(HOME)/models/NemoChonk-95B-A7B-KS33mg-quench
nemochonk-convert:
	nice -n 10 $(PYTHON) -I tools/nemochonk_convert.py convert --model "$(MISTRAL5_MODEL)" \
	    --alloc $(NEMOCHONK_ALLOC) --out "$(NEMOCHONK_CONVERTED)"
nemochonk-convert-verify:
	nice -n 10 $(PYTHON) -I tools/nemochonk_convert.py verify --model "$(MISTRAL5_MODEL)" \
	    --alloc $(NEMOCHONK_ALLOC) --out "$(NEMOCHONK_CONVERTED)"
