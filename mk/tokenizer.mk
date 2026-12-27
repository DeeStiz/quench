# Execute the generator on the build host, even for a cross build.
HOSTCC ?= clang
build/token_classes: tools/token_classes.c src/unicode_tables.h src/unicode_case.h src/tokenizer_internal.h src/tokenizer.h src/model_family.h | build
	$(HOSTCC) -std=c23 -O2 -Wall -Wextra -Werror $< -o $@

build/token_classes.h: build/token_classes
	./$< > $@.tmp && mv $@.tmp $@

CLASS_USERS := $(OBJ)/src/tokenizer.o $(SAN)/src/tokenizer.o build/ace_contract_test.dylib
$(CLASS_USERS): CPPFLAGS += -Ibuild
$(CLASS_USERS): build/token_classes.h
