// quench list, serve and run (src/cli.c), and what quench bench (src/bench.c)
// and quench replay (src/replay.c) share with them.
#ifndef QUENCH_CLI_H
#define QUENCH_CLI_H

#include "model_plan.h"

#include <jansson.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

void quench_help(FILE *out);

// Runs argv[1] when it is one of these commands and returns its exit status,
// or -1 when it is another command.
int quench_cli_main(int argc, char **argv);

// Seconds on a clock that only moves forward.
double cli_now(void);
void cli_print_command(FILE *out, const char *const *args);
int cli_memory_budget(qd_hardware *hw, qd_hardware *available);
// Keep command stdout machine-readable. Send planning details to stderr
// except when printing a human-readable recommendation.
void cli_print_memory(FILE *out, const qd_memory_plan *p, const qd_hardware *available);
void cli_fit_advice(qd_plan_context *plan, qd_plan_options o, const qd_hardware *available);
// The model's folder, without a trailing slash. 0 when it exists; otherwise
// 1 after a message with what is installed.
int cli_find_model(const char *arg, char *dir, size_t size);
// The total size of the files directly in dir.
uint64_t cli_folder_bytes(const char *dir);
// 1 when something listens on this port of 127.0.0.1.
int cli_port_in_use(int port);
// A port of 127.0.0.1 that nothing uses, or -1.
int cli_free_port(void);
// Runs args (the program, the model, options, NULL) from folder unless it is
// NULL, and waits until the server answers on port. 0, or -1 after a message.
// started gets its process ID. It is stopped when this process ends.
int cli_start_server(const char *const *args, int port, const char *folder, long *started);
void cli_stop_server(void);
// Posts JSON and waits for the whole response. The HTTP status, or -1. why gets
// the message of an error response.
int cli_post(int port, const char *path, const json_t *body, char *why, size_t size);

#endif
