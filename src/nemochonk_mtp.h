// The standalone GGUF next-token layer. The target always verifies its proposals.
#ifndef QUENCH_NEMOCHONK_MTP_H
#define QUENCH_NEMOCHONK_MTP_H

#include "vision.h"
#include <stddef.h>
#include <stdint.h>

typedef struct nk_mtp nk_mtp;

// Inspect the companion in directory/companions without loading weights.
// *state excludes the per-position caches.
int nk_mtp_plan(const char *directory, uint64_t *weights, uint64_t *state,
                uint64_t *per_position, char *error, size_t size);

// Within the target's open stage session. Close before stage_close.
nk_mtp *nk_mtp_open(const char *directory, uint32_t capacity, char *error, size_t size);
void nk_mtp_close(nk_mtp *d);

// Seed physical cache row zero with (zero hidden, first prompt token).
// Both begin and feed accept the target's validated image features during
// prompt ingestion only. Neither keeps a reference across calls.
int nk_mtp_begin(nk_mtp *d, uint32_t first_token, const qv_prompt *vision,
                 double *gpu, char *error, size_t size);

// Cache pairs of normalized target readouts (BF16 [rows,3072] starting
// at row first of the hidden handle) and the tokens immediately following
// them. Position p pairs h[p] with token[p+1]. A smaller pos rewinds.
int nk_mtp_feed(nk_mtp *d, uint32_t pos, uint32_t hidden, uint32_t first,
                const uint32_t *next, uint32_t rows, const qv_prompt *vision, double *gpu,
                char *error, size_t size);

// Starting with (hidden[first], token), predict depth IDs, feeding each
// prediction back with the head's own readout. Overwrite speculative rows
// with target pairs via nk_mtp_feed before the next call.
int nk_mtp_propose(nk_mtp *d, uint32_t pos, uint32_t hidden, uint32_t first,
                   uint32_t token, uint32_t depth, uint32_t *out, double *gpu,
                   char *error, size_t size);

#endif
