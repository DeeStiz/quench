# Shared BF16 host sampler. ACE uses its existing windowed repetition rule.
ENGINE_SOURCES += src/logit_sampler.c src/target_sampling.c

build/logit_sampler_test: $(OBJ)/tests/logit_sampler_test.o $(OBJ)/src/logit_sampler.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: logit-sampler-test
logit-sampler-test: build/logit_sampler_test
	build/logit_sampler_test
portable-test: logit-sampler-test qwen4-sampler-test

.PHONY: qwen4-sampler-test
qwen4-sampler-test: build/qwen4_sampler_test
	build/qwen4_sampler_test

build/qwen4_sampler_test: $(OBJ)/tests/qwen4_sampler_test.o $(OBJ)/src/target_sampling.o
	$(CC) $(LDFLAGS) $(DEAD_STRIP_LDFLAGS) $^ -lm -o $@
