# Qwen4-Exp (Qwen3.8-Flash-Next) modular adapter, graph builder, and Metal kernels.
ENGINE_SOURCES += src/qwen4_exp_graph.c src/qwen4_exp.c
STAGE_AIR += build/q4x_ops.air

Q4X_TEST_OBJS := $(OBJ)/tests/qwen4_exp_test.o $(OBJ)/src/qwen4_exp_graph.o \
  $(OBJ)/src/qwen4_ple.o $(OBJ)/src/expert_layer.o $(OBJ)/src/moe_experts.o \
  $(OBJ)/src/expert_store.o $(OBJ)/src/step_ops.o $(OBJ)/src/scratch_pool.o \
  $(QWEN35_OPS) $(CHECKPOINT)

build/qwen4_exp_test: $(Q4X_TEST_OBJS) Makefile | build
	$(CC) $(LDFLAGS) $(Q4X_TEST_OBJS) $(JSON_LIBS) -lm -lpthread -o $@

.PHONY: qwen4-exp-test
qwen4-exp-test: build/qwen4_exp_test
	build/qwen4_exp_test

portable-test: qwen4-exp-test
