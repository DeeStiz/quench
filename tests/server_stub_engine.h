// Force-included when src/server_main.c is compiled for
// build/quench-server-stub (mk/server_queue.mk): the server's engine calls
// are renamed to the scripted engine in tests/server_stub_engine.c, so the
// real HTTP, chat and queue code runs with no model and no GPU. Nothing in
// quench-server itself knows about it.
#ifndef QUENCH_SERVER_STUB_ENGINE_H
#define QUENCH_SERVER_STUB_ENGINE_H

#define qd_engine_open qd_stub_engine_open
#define qd_engine_stream qd_stub_engine_stream
#define qd_engine_close qd_stub_engine_close
#define qd_engine_capacity qd_stub_engine_capacity
#define qd_engine_warm qd_stub_engine_warm
#define qd_engine_error qd_stub_engine_error
#define qd_engine_arch qd_stub_engine_arch
#define qd_engine_draft_mode qd_stub_engine_draft_mode
#define qd_engine_prefill qd_stub_engine_prefill
#define qd_engine_shed_parked qd_stub_engine_shed_parked

#endif
