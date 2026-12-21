# Pure-CPU unit test for O(1) suffix copy drafter (src/copy_draft.h).
.PHONY: copy-draft-test
copy-draft-test: build/copy_draft_test
	build/copy_draft_test

portable-test: copy-draft-test

build/copy_draft_test: $(OBJ)/tests/copy_draft_test.o
	$(CC) $(LDFLAGS) $^ -o $@
