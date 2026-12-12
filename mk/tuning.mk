ENGINE_SOURCES += src/tuning.c src/tune_device.m
$(OBJ)/src/tune_device.o: src/tune_device.m Makefile | $(OBJ)/src
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(JSON_CFLAGS) $(DEPFLAGS) -c $< -o $@

all: build/quench-tune
build/quench-tune: $(OBJ)/src/tune_main.o $$(ENGINE_OBJECTS)
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

.PHONY: tuning-test
tuning-test: build/tuning_test build/tune_profile_test
	build/tuning_test
	build/tune_profile_test
build/tuning_test: $(OBJ)/tests/tuning_test.o
	$(CC) $(LDFLAGS) $^ -o $@

$(OBJ)/tests/tune_profile_test.o: tests/tune_profile_test.m Makefile | $(OBJ)/tests
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(JSON_CFLAGS) $(DEPFLAGS) -c $< -o $@
build/tune_profile_test: $(OBJ)/tests/tune_profile_test.o $$(filter-out $$(OBJ)/src/tune_device.o,$$(ENGINE_OBJECTS))
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@
