# The memory planner in quench-server (src/server_plan.c; its portable test
# binaries are in the Makefile). check.o is the quench check command only.
build/quench-server: $(OBJ)/src/server_catalog.o $(OBJ)/src/server_codex.o \
  $(OBJ)/src/server_codex_text.o $(OBJ)/src/server_plan.o $(filter-out $(OBJ)/src/check.o,$(PLAN))

# The decision, the plan the server would make, and quench-server --plan,
# which opens no model, lane or stage device.
.PHONY: server-plan-test
server-plan-test: build/server_plan_test build/server_plan_cli build/quench-server
	build/server_plan_test
	$(PYTHON) tests/server_plan_test.py build/server_plan_cli build/quench-server
