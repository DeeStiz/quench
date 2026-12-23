# The chat template interpreter (src/jinja.h) and the prompts rendered with a
# checkpoint's own template (src/chat_template.h). $(CHAT) links both.
build/jinja_cli: $(OBJ)/tests/jinja_cli.o $(CHAT)
	$(CC) $(LDFLAGS) $^ $(JSON_LIBS) -lm -o $@

.PHONY: jinja-test jinja-reference-test chat-template-test chat-template-models-test
jinja-test: build/jinja_cli
	$(PYTHON) tests/jinja_test.py build/jinja_cli
chat-template-test: build/chat_cli
	$(PYTHON) tests/chat_template_test.py build/chat_cli
portable-test: jinja-test chat-template-test

# Against Jinja2 itself. TEMPLATE_PYTHON needs transformers.
TEMPLATE_PYTHON ?= $(HOME)/.local/share/omlx-python315/0.8.5/bin/python
jinja-reference-test: build/jinja_cli
	$(TEMPLATE_PYTHON) tests/jinja_test.py build/jinja_cli --reference

# Prompts and token IDs from the templates of real checkpoints. This reads
# their tokenizers, not their weights.
TEMPLATE_MODELS ?= $(patsubst %/config.json,%,$(wildcard \
  $(HOME)/models/*/config.json $(HOME)/models/*/*/config.json))
chat-template-models-test: build/chat_cli
	$(TEMPLATE_PYTHON) tests/chat_template_models_test.py build/chat_cli $(TEMPLATE_MODELS)
