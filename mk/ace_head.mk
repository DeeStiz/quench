# ACE-Music stage output heads as engine head restrictions (src/ace_head.*):
# the restriction each LM stage applies through qd_engine_set_head. CPU only;
# the engine binaries do not link it until the ACE pipeline does.
ACE_HEAD_SOURCES := src/ace_head.c src/ace_contract.c src/tokenizer.c
ACE_HEAD_HEADERS := src/ace_head.h src/ace_contract.h src/adapter.h src/engine.h src/tokenizer.h

# Every ID of a 280,845-logit head (the ACE LM's) against ace_head_allows,
# on the pinned tokenizer (tokenizer files only).
build/ace_head_cli: tests/ace_head_cli.c $(ACE_HEAD_SOURCES) $(ACE_HEAD_HEADERS) | build
	$(CC) -std=c23 -O2 -Wall -Wextra -Werror $(JSON_CFLAGS) tests/ace_head_cli.c $(ACE_HEAD_SOURCES) $(JSON_LIBS) -o $@

.PHONY: ace-head-test
ace-head-test: build/ace_head_cli
	build/ace_head_cli "$(ACE_MODEL)/lm" 280845 > /dev/null
