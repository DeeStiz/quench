// Standalone stage owner for the bidirectional Decision network.
#include "decision_internal.h"
#include "stage_session.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int stage_buffer(size_t bytes);
void *stage_data(unsigned index);
int stage_map_file(int fd, uint64_t offset, size_t bytes);
int stage_mapped_slice(unsigned source, size_t skip, size_t size);
int stage_op_with_read_mask(const char *, const uint32_t *, uint32_t, const uint32_t *,
                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
uint32_t stage_op_count(void);
void stage_truncate_ops(uint32_t count);
double stage_gpu_seconds(void);
double stage_run_range(uint32_t begin, uint32_t end);

typedef struct decision_gpu {
  qd_stage_session *session;
  uint32_t file, embedding, norm, head, ids, codes, logits, angles, lut;
  uint32_t x, z, q, k, v, gate, up, quantized, expanded, product;
} decision_gpu;

void decision_metal_unload(decision *d) {
  if (d && d->gpu) {
    qd_stage_session_close(d->gpu->session);
    free(d->gpu);
    d->gpu = NULL;
  }
}

size_t decision_metal_bytes(const decision *d) {
  // Allow 2 GiB for max-context scratch (~1.2 GiB), pipelines and driver.
  return d->bytes + (2ull << 30);
}

static int slice(decision *d, uint32_t *id, const void *base, size_t bytes) {
  size_t offset = (const uint8_t *)base - (const uint8_t *)d->map;
  int handle = stage_mapped_slice(d->gpu->file, offset, bytes);
  if (handle < 0)
    return -1;
  *id = handle;
  return 0;
}

static int buffer(uint32_t *id, size_t bytes) {
  int handle = stage_buffer(bytes);
  if (handle < 0)
    return -1;
  *id = handle;
  return 0;
}

static int prepare(decision *d, const char *lib, char *error, size_t size) {
  decision_gpu *g = d->gpu = calloc(1, sizeof *g);
  if (!g) {
    snprintf(error, size, "out of memory opening Decision");
    return -1;
  }
  g->session = qd_stage_session_open(lib, error, size);
  if (!g->session)
    goto fail;

  snprintf(error, size, "cannot map Decision tensors on Metal");
  int file = stage_map_file(d->fd, 0, d->bytes);
  if (file < 0)
    goto fail;
  g->file = file;
  if (slice(d, &g->embedding, d->embedding, VOCAB * HIDDEN * 2) ||
      slice(d, &g->head, d->head, VOCAB * HIDDEN * 2) ||
      slice(d, &g->norm, d->norm, HIDDEN * 2))
    goto fail;
  for (int i = 0; i < LAYERS; ++i) {
    decision_layer *a = d->layers + i;
    if (slice(d, &a->pre_id, a->pre, HIDDEN * 2) || slice(d, &a->post_id, a->post, HIDDEN * 2))
      goto fail;
    projection *projs[] = {&a->q, &a->k, &a->v, &a->o, &a->gate, &a->up, &a->down};
    for (int j = 0; j < 7; ++j) {
      projection *p = projs[j];
      size_t n = p->rows * p->cols;
      if (slice(d, &p->weights_id, p->weight, p->blocks ? n / 2 : n))
        goto fail;
      p->blocks_id = p->weights_id;
      if (p->blocks && slice(d, &p->blocks_id, p->blocks, n / BLOCK))
        goto fail;
    }
  }
  snprintf(error, size, "cannot allocate Decision Metal workspace");
  const size_t row = DECISION_CONTEXT * sizeof(float);
  if (buffer(&g->ids, DECISION_CONTEXT * sizeof(uint32_t)) ||
      buffer(&g->codes, sizeof d->codes[0]) || buffer(&g->lut, sizeof d->fp8) ||
      buffer(&g->logits, OPTIONS * sizeof(float)) || buffer(&g->angles, row * HEAD) ||
      buffer(&g->x, row * HIDDEN) || buffer(&g->z, row * HIDDEN) || buffer(&g->q, row * HIDDEN) ||
      buffer(&g->k, row * KV) || buffer(&g->v, row * KV) ||
      buffer(&g->gate, row * FF) || buffer(&g->up, row * FF) || buffer(&g->product, row * FF) ||
      buffer(&g->quantized, DECISION_CONTEXT * FF * 2) || buffer(&g->expanded, HIDDEN * FF * 2))
    goto fail;
  memcpy(stage_data(g->lut), d->fp8, sizeof d->fp8);
  decision_yarn(stage_data(g->angles), DECISION_CONTEXT);
  return 0;
fail:
  decision_metal_unload(d);
  return -1;
}

static uint32_t bits(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return u;
}

// Every kernel uses four SIMD groups. Only mark the actual file inputs
// read-only so a file handle accidentally bound for output is rejected.
#define OP(name, gx, gy, mask, params, ...) \
  stage_op_with_read_mask("decision_" #name, (uint32_t[]){__VA_ARGS__}, \
                          sizeof((uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t), \
                          params, gx, gy, 1, 128, mask)
#define PARAM(...) (uint32_t[8]){__VA_ARGS__}

static int linear(decision_gpu *g, const projection *a, uint32_t n, uint32_t in,
                  uint32_t out, int add) {
  uint32_t rows = a->rows, cols = a->cols, packed = a->blocks != NULL;
  return OP(quantize, n * cols / 128, 1, 0, PARAM(bits(a->input), packed), in, g->quantized) ||
         OP(unpack, rows * cols / (packed ? 256 : 128), 1, 3, PARAM(packed),
            a->weights_id, a->blocks_id, g->lut, g->expanded) ||
         OP(matmul, rows / 64, (n + 63) / 64, 0, PARAM(cols, rows, n),
            g->quantized, g->expanded, g->product) ||
         OP(scale, n * rows / 128, 1, 0, PARAM(bits(a->scale * a->input), add), g->product, out);
}

static int submit(double *gpu_time) {
  double elapsed = stage_run_range(0, stage_op_count());
  *gpu_time += stage_gpu_seconds();
  stage_truncate_ops(0);
  return elapsed < 0;
}

int decision_metal_forward(decision *d, const char *library, const decision_prompt *p,
                           int isolate, float *logits, char *error, size_t size) {
  if (!p->tokens.count || p->tokens.count > DECISION_CONTEXT) {
    snprintf(error, size, "invalid Decision token count");
    return -1;
  }
  if (!d->gpu && prepare(d, library, error, size))
    return -1;
  decision_gpu *g = d->gpu;
  uint32_t n = p->tokens.count, boundary = isolate ? p->boundary : 0;
  memcpy(stage_data(g->ids), p->tokens.ids, n * sizeof(uint32_t));
  memcpy(stage_data(g->codes), d->codes[p->kind], p->count * sizeof(uint32_t));
  if (OP(embed, n * HIDDEN / 128, 1, 1, NULL, g->embedding, g->ids, g->x))
    goto fail;
  // Bound command buffer duration for long reads. The session and all
  // intermediate tensors remain on device across these synchronous submits.
  double gpu_time = 0;
  int batch = n > 512 ? 1 : 4;
  for (int i = 0; i < LAYERS; ++i) {
    const decision_layer *a = d->layers + i;
    if (OP(norm, n, 1, 2, PARAM(0), g->x, a->pre_id, g->z) ||
        linear(g, &a->q, n, g->z, g->q, 0) ||
        linear(g, &a->k, n, g->z, g->k, 0) ||
        linear(g, &a->v, n, g->z, g->v, 0) ||
        OP(rope, n * HIDDEN / 256, 1, 0, PARAM(HIDDEN), g->q, g->angles) ||
        OP(rope, n * KV / 256, 1, 0, PARAM(KV), g->k, g->angles) ||
        OP(attention, HIDDEN / HEAD, n, 0, PARAM(n, boundary), g->q, g->k, g->v, g->z) ||
        linear(g, &a->o, n, g->z, g->x, 1) ||
        OP(norm, n, 1, 2, PARAM(0), g->x, a->post_id, g->z) ||
        linear(g, &a->gate, n, g->z, g->gate, 0) ||
        linear(g, &a->up, n, g->z, g->up, 0) ||
        OP(swiglu, n * FF / 128, 1, 0, NULL, g->gate, g->up) ||
        linear(g, &a->down, n, g->gate, g->x, 1) ||
        ((i + 1) % batch == 0 && submit(&gpu_time)))
      goto fail;
  }
  if (OP(norm, 1, 1, 2, PARAM(n - 1), g->x, g->norm, g->z) ||
      OP(head, p->count, 1, 2, NULL, g->z, g->head, g->codes, g->logits) || submit(&gpu_time))
    goto fail;
  memcpy(logits, stage_data(g->logits), p->count * sizeof(float));
  for (int i = 0; i < p->count; ++i)
    if (!isfinite(logits[i]))
      goto fail;
  if (getenv("QUENCH_PROFILE_DECISION"))
    fprintf(stderr, "Decision Metal: %u tokens, GPU %.3f ms\n", n, gpu_time * 1000);
  return 0;
fail:
  snprintf(error, size, "Decision Metal inference failed");
  decision_metal_unload(d);
  return -1;
}
