# quench-server --record (src/server_record.c) and quench replay (src/replay.c).
build/quench-server: $(OBJ)/src/server_record.o $(OBJ)/src/model_mark.o
build/quench: $(OBJ)/src/replay.o $(OBJ)/src/model_mark.o

# Records chats of the stub server and replays them, with no model or GPU.
.PHONY: replay-http-test
replay-http-test: build/quench-server-stub build/quench
	$(PYTHON) tests/replay_http_test.py build/quench-server-stub build/quench
