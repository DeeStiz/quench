ENGINE_SOURCES += src/tuning.c src/tune_report.c src/tune_device.m src/optimization_probe.m
$(OBJ)/src/tune_device.o $(OBJ)/src/optimization_probe.o: $(OBJ)/src/%.o: src/%.m Makefile | $(OBJ)/src
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(JSON_CFLAGS) $(DEPFLAGS) -c $< -o $@

all: build/quench-tune
build/quench-tune: $(OBJ)/src/tune_main.o $$(ENGINE_OBJECTS)
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@

# The text of `quench tune`, without Metal.
.PHONY: tune-report-test
tune-report-test: build/tune_report_test
	build/tune_report_test
build/tune_report_test: $(OBJ)/tests/tune_report_test.o $(OBJ)/src/tune_report.o
	$(CC) $(LDFLAGS) $^ -o $@
portable-test: tune-report-test

.PHONY: tuning-test
tuning-test: build/tuning_test build/tune_profile_test
	build/tuning_test
	build/tune_profile_test
build/tuning_test: $(OBJ)/tests/tuning_test.o
	$(CC) $(LDFLAGS) $^ -o $@

$(OBJ)/tests/tune_profile_test.o: tests/tune_profile_test.m Makefile | $(OBJ)/tests
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(JSON_CFLAGS) $(DEPFLAGS) -c $< -o $@
build/tune_profile_test: $(OBJ)/tests/tune_profile_test.o $$(filter-out $$(OBJ)/src/tune_device.o $$(OBJ)/src/optimization_probe.o,$$(ENGINE_OBJECTS))
	$(CC) $(LDFLAGS) -fobjc-arc $^ $(APPLE_LIBS) $(JSON_LIBS) -o $@
