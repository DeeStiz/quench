# Shared BF16 host sampler. ACE uses its existing windowed repetition rule.
ENGINE_SOURCES += src/logit_sampler.c

build/logit_sampler_test: $(OBJ)/tests/logit_sampler_test.o $(OBJ)/src/logit_sampler.o
	$(CC) $(LDFLAGS) $^ -lm -o $@

.PHONY: logit-sampler-test
logit-sampler-test: build/logit_sampler_test
	build/logit_sampler_test
