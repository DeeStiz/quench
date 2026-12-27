# Constrained decoding for response_format and tool_choice: byte grammars
# (src/grammar.c), JSON Schema to grammar rules (src/json_*.c), the reply
# format of each chat family (src/chat_grammar.c), what a request asks for
# (src/chat_form.c) and what holds a reply to it (src/chat_guard.c).
JSON_GRAMMAR := $(addprefix $(OBJ)/src/,grammar.o json_grammar.o json_index.o json_string.o json_number.o json_pattern.o)
REPLY_GRAMMAR := $(OBJ)/src/chat_grammar.o $(JSON_GRAMMAR)
REPLY_FORM := $(OBJ)/src/chat_form.o $(OBJ)/src/chat_guard.o $(REPLY_GRAMMAR)

build/quench-server: $(REPLY_FORM)
build/model_family_test: $(REPLY_GRAMMAR)

.PHONY: json-grammar-test chat-grammar-test chat-form-test
portable-test: json-grammar-test chat-grammar-test chat-form-test

# Texts a schema's grammar must take or refuse, then random texts from many
# schemas against a separate validator.
json-grammar-test: build/json_grammar_test
	$<
	$(PYTHON) tests/json_grammar_test.py $<

# Random replies read back with each family's own reader. GRAMMAR_MODELS adds
# real model folders to the small tokenizers the test makes.
chat-grammar-test: build/chat_grammar_cli build/chat_cli
	$(PYTHON) tests/chat_grammar_test.py $^ $(GRAMMAR_MODELS)

chat-form-test: build/chat_guard_test build/chat_form_test
	build/chat_guard_test
	build/chat_form_test

build/json_grammar_test: $(OBJ)/tests/json_grammar_test.o $(JSON_GRAMMAR)
build/chat_grammar_cli: $(OBJ)/tests/chat_grammar_cli.o $(REPLY_GRAMMAR) $(CHAT)
build/chat_guard_test: $(OBJ)/tests/chat_guard_test.o $(OBJ)/src/chat_guard.o $(OBJ)/src/grammar.o
build/chat_form_test: $(OBJ)/tests/chat_form_test.o $(REPLY_FORM) $(CHAT)
build/json_grammar_test build/chat_grammar_cli build/chat_guard_test build/chat_form_test:
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

# One-token mask and selection costs on a checkpoint's vocabulary (CPU only).
build/mask_bench: $(OBJ)/tests/mask_bench.o $(REPLY_GRAMMAR) $(CHAT) \
                  $(OBJ)/src/logit_sampler.o $(OBJ)/src/score_groups.o \
                  $(OBJ)/src/target_sampling.o $(OBJ)/src/target_order.o
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@
