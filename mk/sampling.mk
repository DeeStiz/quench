# Shared BF16 host sampler. ACE uses its existing windowed repetition rule.
ENGINE_SOURCES += src/logit_sampler.c src/score_groups.c src/target_sampling.c src/target_order.c

# The test includes src/logit_sampler.c to reach its static helpers.
build/logit_sampler_test: $(OBJ)/tests/logit_sampler_test.o $(OBJ)/src/score_groups.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: logit-sampler-test
logit-sampler-test: build/logit_sampler_test
	build/logit_sampler_test

# Single-threaded qs_draw timing at 151,936 and 262,144 IDs (CPU only).
build/logit_sampler_bench: $(OBJ)/tests/logit_sampler_bench.o $(OBJ)/src/logit_sampler.o $(OBJ)/src/score_groups.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: logit-sampler-benchmark
logit-sampler-benchmark: build/logit_sampler_bench
	build/logit_sampler_bench
portable-test: logit-sampler-test qwen4-sampler-test

.PHONY: qwen4-sampler-test
qwen4-sampler-test: build/qwen4_sampler_test
	build/qwen4_sampler_test

build/qwen4_sampler_test: $(OBJ)/tests/qwen4_sampler_test.o $(OBJ)/src/target_sampling.o \
                           $(OBJ)/src/target_order.o $(OBJ)/src/logit_sampler.o $(OBJ)/src/score_groups.o
	$(CC) $(LDFLAGS) $(DEAD_STRIP_LDFLAGS) $^ -lm -o $@

# Replay a local 128-row Qwen4 BF16 capture on the CPU.
build/target_sampler_bench: $(OBJ)/tests/target_sampler_bench.o $(OBJ)/src/target_sampling.o \
                            $(OBJ)/src/target_order.o \
                            $(OBJ)/src/score_groups.o $(OBJ)/src/logit_sampler.o
	$(CC) $(LDFLAGS) $^ -lm -o $@
