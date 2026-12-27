# Parser and sampler checks built with AddressSanitizer and
# UBSan in a directory of their own. Where the compiler cannot link these, the
# build fails. UNSANITIZED=1 builds and runs the same tests without them.
SAN := build/$(if $(UNSANITIZED),unsanitized,sanitized)
SANITIZE := $(if $(UNSANITIZED),,-g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all)
san_note = $(if $(UNSANITIZED),@echo "NOT SANITIZED: $@")
san_objects = $(patsubst $(OBJ)/%,$(SAN)/%,$(1))

$(SAN)/%.o: %.c Makefile mk/sanitize.mk
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(STRICT) $(SANITIZE) $(JSON_CFLAGS) $(DEPFLAGS) -c $< -o $@

SAN_TESTS := bind_layout_test park_store_test http_body_test chat_guard_test api_anthropic_test \
  gguf_test gguf_model_test server_http_test json_grammar_test segment_cache_test logit_sampler_test
SAN_TOOLS := jinja_cli tokenizer_cli parser_mutation_test
$(SAN)/bind_layout_test: $(SAN)/src/bind_layout.o
$(SAN)/park_store_test: $(SAN)/src/park_store.o
$(SAN)/logit_sampler_test: $(SAN)/src/score_groups.o
$(SAN)/http_body_test: $(SAN)/src/http_body.o
$(SAN)/chat_guard_test: $(SAN)/src/chat_guard.o $(SAN)/src/grammar.o
$(SAN)/api_anthropic_test: $(SAN)/src/api_anthropic.o
$(SAN)/gguf_test: $(SAN)/src/gguf.o
$(SAN)/gguf_model_test: $$(call san_objects,$$(GGUF_MODEL))
$(SAN)/server_http_test: $(addprefix $(SAN)/src/,server_http.o server_access.o server_connections.o http_body.o api_anthropic.o)
$(SAN)/json_grammar_test: $$(call san_objects,$$(JSON_GRAMMAR))
$(SAN)/jinja_cli $(SAN)/segment_cache_test: $(call san_objects,$(CHAT))
$(SAN)/tokenizer_cli: $(call san_objects,$(TOKENIZER))
$(SAN)/parser_mutation_test: $(call san_objects,$(CHAT) $(CHECKPOINT)) $$(call san_objects,$$(JSON_GRAMMAR))
$(addprefix $(SAN)/,$(SAN_TESTS) $(SAN_TOOLS)): $(SAN)/%: $(SAN)/tests/%.o
	$(san_note)
	$(CC) $(LDFLAGS) $(SANITIZE) $(filter %.o,$^) $(JSON_LIBS) -lm -pthread -o $@

# parser-mutation-test damages checkpoint headers, GGUF files, chat templates
# and schemas. Its cases follow from their numbers, so a failure repeats. After
# changing a parser, try more of them: make parser-mutation-test MUTATIONS=20000.
# The nested templates of jinja-test need more stack with sanitizers.
MUTATIONS ?= 500
.PHONY: sanitize-test sanitize-unit-test parser-mutation-test
sanitize-test: sanitize-unit-test parser-mutation-test $(SAN)/jinja_cli
	ulimit -s 65520; $(PYTHON) tests/jinja_test.py $(SAN)/jinja_cli
sanitize-unit-test: $(addprefix $(SAN)/,$(SAN_TESTS))
	set -e; for test in $^; do $$test; done
parser-mutation-test: $(SAN)/parser_mutation_test
	$< $(MUTATIONS)
portable-test: sanitize-unit-test parser-mutation-test

-include $(wildcard $(SAN)/src/*.o.d $(SAN)/tests/*.o.d)
