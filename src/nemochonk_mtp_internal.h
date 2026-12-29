// Shared between the MTP companion's inspector, op builder and Metal adapter.
#ifndef QUENCH_NEMOCHONK_MTP_INTERNAL_H
#define QUENCH_NEMOCHONK_MTP_INTERNAL_H

#include "gguf.h"
#include "nemochonk_mtp.h"

enum {
  NKT_DIM = 3072,
  NKT_VOCAB = 262144,
  NKT_CHUNK = 128, // prompt pairs per cache-only graph
  NKT_OPS = 64,
};

enum {
  NKT_EMBED, NKT_HEAD, NKT_ENORM, NKT_HNORM, NKT_EH, NKT_FINAL,
  NKT_ATTN_NORM, NKT_Q, NKT_K, NKT_V, NKT_O,
  NKT_IQ, NKT_IK, NKT_IW, NKT_QN, NKT_QB, NKT_KN, NKT_KB,
  NKT_FFN_NORM, NKT_SC_NORM, NKT_GATE, NKT_BIAS, NKT_DOWN, NKT_UP,
  NKT_LAT_NORM, NKT_SHARED_UP, NKT_SHARED_DOWN, NKT_EXP_UP, NKT_EXP_DOWN,
  NKT_TENSORS
};

typedef struct {
  const qg_tensor *tensor[NKT_TENSORS];
  uint64_t bytes[NKT_TENSORS]; // base buffer (MXFP4 exponents separate)
  uint64_t weights;
} nkt_file;

qg_file *nkt_inspect(const char *directory, nkt_file *file, char *error, size_t size);
void nkt_split_mxfp4(const uint8_t *src, uint8_t *codes, uint8_t *exponents, size_t blocks);

// The companion's tensors by handle, as the graph takes them.
nk_mtp_weights nkt_companion(const uint32_t handle[NKT_TENSORS], uint32_t up_scales,
                             uint32_t down_scales);

typedef struct {
  nk_mtp_weights w;
  uint32_t ids, e, eh, x, normed, attention, shortcut, residual, update;
  uint32_t unit, next, logits, pairs, token;
  nca_cache cache;
  nca_scratch a;
  ncm_scratch m;
} nkt_graph;

// With make == NULL return the budget for fixed buffers only.
uint64_t nkt_buffers(nkt_graph *d, uint32_t capacity, int (*make)(size_t));
// An h[p] pair goes to cache row p+1. Rewrites are legal, gaps are not.
// The return value 0 is reserved for failure (only begin can write row 0).
static inline uint32_t nkt_position(uint32_t pos, uint32_t rows, uint32_t valid, uint32_t cap) {
  return pos < valid && (uint64_t)pos + 1 + rows <= cap ? pos + 1 : 0;
}

enum { NKT_FEED, NKT_PROPOSE, NKT_IMAGE_FEED };
int nkt_register(void);
int nkt_build(qd_graph *g, const nkt_graph *d, uint32_t pos, uint32_t hidden,
              uint32_t first, uint32_t rows, int mode);

#endif
