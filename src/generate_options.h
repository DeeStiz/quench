// Option resolution for quench-generate: the family's draft defaults and the
// checks between options, as a pure function so it can be tested without a
// GPU. Family behaviour comes from model_family.c and provider_policy.c.
#ifndef QUENCH_GENERATE_OPTIONS_H
#define QUENCH_GENERATE_OPTIONS_H

#include "engine.h"
#include "model_family.h"

#include <stddef.h>
#include <stdint.h>

// Requests of this many IDs or more get the family's drafts by default.
enum { QD_FAST_MIN_TOKENS = 32 };

// 1 when the family drafts by copying (and its own drafter) rather than with
// an MTP head: its verifier name comes from the engine's draft mode.
int qd_generate_copy_only(qd_arch arch);

// Fill draft defaults into o for a request of tokens output IDs and check the
// combination. depth_set: --mtp was given. loop_depth: a loop depth was
// requested. Returns 0, or -1 with a usage message in error.
int qd_generate_resolve(qd_arch arch, uint32_t tokens, int depth_set,
                        int loop_depth, qd_engine_options *o, char *error,
                        size_t error_size);

#endif
