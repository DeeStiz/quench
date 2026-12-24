// quench bench (src/bench.c).
#ifndef QUENCH_BENCH_H
#define QUENCH_BENCH_H

// Runs quench bench and returns its exit status: 0 when every length that ran
// gave the expected output, 1 when one did not or nothing ran, 2 for a usage
// error.
int quench_qualify(void);
int quench_diagnose(char *model);
int quench_bench_main(int argc, char **argv);

#endif
