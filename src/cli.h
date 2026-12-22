// quench list, serve and run (src/cli.c).
#ifndef QUENCH_CLI_H
#define QUENCH_CLI_H

#include <stdio.h>

void quench_help(FILE *out);

// Runs argv[1] when it is one of these commands and returns its exit status,
// or -1 when it is another command.
int quench_cli_main(int argc, char **argv);

#endif
