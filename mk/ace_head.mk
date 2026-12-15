# ACE-Music stage output heads as engine head restrictions (src/ace_head.*):
# the restriction each LM stage applies through qd_engine_set_head. CPU only;
# build/quench-music links it with the pipeline.
ACE_HEAD_SOURCES := src/ace_head.c src/ace_contract.c $(TOKENIZER_SOURCES)
ACE_HEAD_OBJECTS = $(call qd_objects,$(ACE_HEAD_SOURCES))

# Every ID of a 280,845-logit head (the ACE LM's) against ace_head_allows,
# on the pinned tokenizer (tokenizer files only).
build/ace_head_cli: $(OBJ)/tests/ace_head_cli.o $$(ACE_HEAD_OBJECTS)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -o $@

.PHONY: ace-head-test
ace-head-test: build/ace_head_cli
	build/ace_head_cli "$(ACE_MODEL)/lm" 280845 > /dev/null
