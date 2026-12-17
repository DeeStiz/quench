.PHONY: stage-lifetime-test
$(OBJ)/tests/stage_lifetime_test.o: tests/stage_lifetime_test.m Makefile | $(OBJ)/tests
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(DEPFLAGS) -c $< -o $@

build/stage_lifetime_test: $(OBJ)/tests/stage_lifetime_test.o $(STAGE_HARDWARE)
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) -o $@

stage-lifetime-test: build/stage_lifetime_test build/stages.metallib
	build/stage_lifetime_test

stage-test: stage-lifetime-test
