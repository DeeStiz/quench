# Sparse projector GGUFs, packed weights and Pixtral geometry. No model or GPU.
build/nemochonk_vision_file_test: $(OBJ)/tests/nemochonk_vision_file_test.o \
    $(OBJ)/src/nemochonk_vision_file.o $(OBJ)/src/gguf.o $(OBJ)/src/weight_read.o
	$(CC) $(LDFLAGS) $^ -lm -lpthread -o $@

.PHONY: nemochonk-vision-file-test
nemochonk-vision-file-test: build/nemochonk_vision_file_test
	$(PYTHON) tests/nemochonk_vision_file_test.py $<
portable-test: nemochonk-vision-file-test
