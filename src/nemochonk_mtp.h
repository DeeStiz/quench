// The one-layer next-token head: the GGUF companion's, or the one inside a
// converted or MLX checkpoint. The target always verifies its proposals.
#ifndef QUENCH_NEMOCHONK_MTP_H
#define QUENCH_NEMOCHONK_MTP_H

#include "mistral5_config.h"
#include "nemochonk_attn.h"
#include "nemochonk_embedding.h"
#include "nemochonk_moe.h"
#include "vision.h"
#include <stddef.h>
#include <stdint.h>

typedef struct nk_mtp nk_mtp;

// The head's matrices, in any format the target's kernels read. moe leaves
// sc_read and ffn_read unset: the head has one residual stream.
typedef struct {
  qd_matrix embed, join, head; // join: [normed embedding, normed hidden] -> dim
  uint32_t embed_norm, hidden_norm, attn_norm, norm; // BF16 [dim]
  nca_weights attn;
  ncm_weights moe;
} nk_mtp_weights;

// Inspect the companion in directory/companions without loading weights.
int nk_mtp_companion(const char *directory, uint64_t *weights, char *error, size_t size);
// Whether a converted or MLX checkpoint holds a head this layer can run. 0, or
// -1 with the reason.
int nk_mtp_check(const m5_config *c, const m5_converted *v, char *error, size_t size);
// Whether the model in directory, of any kind the engine runs, has such a head.
// 0, or -1 with the reason (src/plan_mistral5.c).
int nk_mtp_head(const char *directory, char *error, size_t size);
// The head's buffers besides its weights. *state excludes the per-position caches.
void nk_mtp_state(uint64_t *state, uint64_t *per_position);

// Within the target's open stage session. Close before stage_close. Loads the
// companion, or with own takes the checkpoint's bound head, whose embedding
// rows the target's input stages (kept until close; the target must be idle).
nk_mtp *nk_mtp_open(const char *directory, const nk_mtp_weights *own, const nk_input *input,
                    uint32_t capacity, char *error, size_t size);
void nk_mtp_close(nk_mtp *d);

// The attention cache, a row per position, to save and restore with the
// target's. After restoring rows 0 .. valid - 1, or to continue an earlier
// prompt from there, call nk_mtp_resume.
nca_cache nk_mtp_cache(const nk_mtp *d);
void nk_mtp_resume(nk_mtp *d, uint32_t valid);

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
