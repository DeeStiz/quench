// quench list, serve and run (src/cli.c), and what quench bench shares with
// them (src/bench.c).
#ifndef QUENCH_CLI_H
#define QUENCH_CLI_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

void quench_help(FILE *out);

// Runs argv[1] when it is one of these commands and returns its exit status,
// or -1 when it is another command.
int quench_cli_main(int argc, char **argv);

// Seconds on a clock that only moves forward.
double cli_now(void);
// The model's folder, without a trailing slash. 0 when it exists; otherwise
// 1 after a message with what is installed.
int cli_find_model(const char *arg, char *dir, size_t size);
// The total size of the files directly in dir.
uint64_t cli_folder_bytes(const char *dir);
// The path of a file that ships beside this program. 0, or -1.
int cli_beside(const char *name, char *out, size_t size);
// 1 when something listens on this port of 127.0.0.1.
int cli_port_in_use(int port);

#endif
