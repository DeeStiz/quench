# Memory planner tests (sources and the build/quench link are in the Makefile,
# so the portable build has them).
$(OBJ)/src/hardware_apple.o: src/hardware_apple.m Makefile | $(OBJ)/src
	$(CC) $(CPPFLAGS) $(STRICT) -fobjc-arc $(DEPFLAGS) -c $< -o $@

.PHONY: model-plan-test plan-gpu-test hardware-test
# The GPU verdict for measured, simulated and future Macs (build rule in the
# Makefile, which the portable build has).
hardware-test: build/hardware_test
	build/hardware_test

# Planner arithmetic and verdicts on synthetic checkpoints and simulated Macs.
model-plan-test: build/quench
	$(PYTHON) tests/model_plan_test.py build/quench

# Plans against measured Metal allocations (needs the GPU and real models).
plan-gpu-test: build/quench build/plan_probe build/stages.metallib
	$(PYTHON) tests/plan_gpu_test.py build/quench build/plan_probe build/stages.metallib
