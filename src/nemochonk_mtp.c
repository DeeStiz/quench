// Native execution of the Nano MTP head, in the target's stage session. The
// target uses its own weights, position and rollback state.
#include "nemochonk_mtp_internal.h"
#include "ggml_unpack.h"
#include "graph_cache.h"
#include "stage_device.h"
#include "weight_read.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

struct nk_mtp {
  nkt_graph graph;
  qd_graph_cache graphs;
  const nk_input *input; // the target's, for a checkpoint's own head
  uint32_t valid;
};

static int fail(char *error, size_t size, const char *reason) {
  if (size)
    snprintf(error, size, "NemoChonk MTP: %s", reason);
  return -1;
}

// Keep the E2M1 weights packed. Convert a bounded window at a time to the
// format read by the same expert dispatches as a native MXFP4 checkpoint.
static int split(int fd, uint64_t offset, uint64_t blocks, uint8_t *codes, uint8_t *scales) {
  enum { WINDOW = 1 << 19 };
  uint8_t *raw = malloc(WINDOW * 17);
  if (!raw)
    return -1;
  int st = 0;
  for (uint64_t at = 0; at < blocks; at += WINDOW) {
    size_t n = blocks - at < WINDOW ? blocks - at : WINDOW;
    if (qd_weight_read_one(fd, raw, offset + at * 17, n * 17)) {
      st = -1;
      break;
    }
    nkt_split_mxfp4(raw, codes + at * 16, scales + at, n);
  }
  free(raw);
  return st;
}

typedef struct {
  uint32_t w[NKT_TENSORS], up_scales, down_scales;
} handles;

static int bind_tensor(handles *d, const nkt_file *f, uint32_t i, int fd, uint64_t base) {
  const qg_tensor *t = f->tensor[i];
  uint64_t offset = base + t->offset;
  int h;
  if (f->bytes[i] == t->bytes) {
    h = stage_map_file(fd, offset, t->bytes);
  } else {
    h = stage_buffer(f->bytes[i]);
    void *data = h > 0 ? stage_data((uint32_t)h) : NULL;
    if (!data)
      return -1;
    if (t->type == QG_TYPE_MXFP4) {
      uint64_t blocks = t->elements / 32;
      int s = stage_buffer(blocks);
      uint8_t *scales = s > 0 ? stage_data((uint32_t)s) : NULL;
      if (!scales)
        return -1;
      stage_pin_buffers();
      if (split(fd, offset, blocks, data, scales) || stage_seal_buffer((uint32_t)s))
        return -1;
      if (i == NKT_EXP_UP)
        d->up_scales = (uint32_t)s;
      else
        d->down_scales = (uint32_t)s;
    } else {
      void *raw = malloc(t->bytes);
      int st = !raw || qd_weight_read_one(fd, raw, offset, t->bytes) ||
               qd_ggml_unpack(t->type, raw, t->elements, data);
      free(raw);
      if (st)
        return -1;
    }
    if (stage_seal_buffer((uint32_t)h))
      return -1;
  }
  if (h <= 0)
    return -1;
  d->w[i] = (uint32_t)h;
  return 0;
}

static int load(nkt_graph *d, const char *directory, char *error, size_t size) {
  nkt_file f;
  handles h = {0};
  qg_file *g = nkt_inspect(directory, &f, error, size);
  if (!g)
    return -1;
  int fd = open(qg_path(g), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  struct stat info;
  int st = 0;
  if (fd < 0 || fstat(fd, &info) || !S_ISREG(info.st_mode) ||
      (uint64_t)info.st_size != qg_file_bytes(g))
    st = fail(error, size, "cannot open the inspected companion");
  for (uint32_t i = 0; i < NKT_TENSORS && !st; ++i)
    if (bind_tensor(&h, &f, i, fd, qg_data_offset(g))) {
      if (size)
        snprintf(error, size, "NemoChonk MTP: cannot bind %s", f.tensor[i]->name);
      st = -1;
    }
  if (fd >= 0)
    close(fd);
  qg_close(g);
  d->w = nkt_companion(h.w, h.up_scales, h.down_scales);
  return st;
}

nk_mtp *nk_mtp_open(const char *directory, const nk_mtp_weights *own, const nk_input *input,
                    uint32_t capacity, char *error, size_t size) {
  if (!capacity || capacity > QD_ENGINE_MAX_CAPACITY) {
    fail(error, size, "invalid capacity");
    return NULL;
  }
  nk_mtp *d = calloc(1, sizeof *d);
  if (!d || qd_graph_cache_init(&d->graphs, 16) || nkt_register()) {
    fail(error, size, "cannot initialize the draft graph");
    goto failed;
  }
  if (own) {
    d->graph.w = *own;
    d->input = input;
  } else if (load(&d->graph, directory, error, size)) {
    goto failed;
  }
  if (!nkt_buffers(&d->graph, capacity, stage_buffer)) {
    fail(error, size, "cannot allocate the draft buffers");
    goto failed;
  }
  float *unit = stage_data(d->graph.unit);
  if (!unit || !stage_data(d->graph.ids) || !stage_data(d->graph.token) ||
      !stage_data(d->graph.next) || !stage_data(d->graph.e)) {
    fail(error, size, "cannot access the draft buffers");
    goto failed;
  }
  *unit = 90.0f; // sigmoid rounds to 1 for the single-stream MoE read
  for (uint32_t i = 0; own && i < NKT_CHUNK; ++i) // rows of the staged embeddings
    ((uint32_t *)stage_data(d->graph.ids))[i] = i;
  return d;
failed:
  nk_mtp_close(d);
  return NULL;
}

void nk_mtp_close(nk_mtp *d) {
  if (d)
    qd_graph_cache_free(&d->graphs);
  free(d); // stage_close releases all buffers with the target's
}

nca_cache nk_mtp_cache(const nk_mtp *d) { return d->graph.cache; }
void nk_mtp_resume(nk_mtp *d, uint32_t valid) { d->valid = valid; }

// Use the same projected BF16 rows as the target, including any patches
// that fall on a chunk boundary. Keep text in the companion's embedding
// space. The shared overlay skips the row breaks and end-of-image token.
static int image_embed(nkt_graph *d, const qv_prompt *vision, uint32_t pos,
                       const uint32_t *ids, uint32_t rows) {
  const uint8_t *table = stage_mapped_data(d->w.embed.weight);
  uint16_t *e = stage_data(d->e);
  if (!table || vision->dim != NKT_DIM || vision->count > QV_IMAGES)
    return -1;
  for (uint32_t i = 0; i < rows; ++i) {
    size_t stride = NKT_DIM / 32 * 34; // Q8_0
    if (qd_ggml_unpack(QG_TYPE_Q8_0, table + ids[i] * stride, NKT_DIM, e + i * NKT_DIM))
      return -1;
  }
  nk_input input = {.view[NK_CODES] = {.chunk = (unsigned char *)e, .stride = NKT_DIM * 2}};
  nk_images_stage(&input, vision, pos, rows);
  return 0;
}

static int run(nk_mtp *d, uint32_t pos, uint32_t hidden, uint32_t first, const uint32_t *ids,
               uint32_t rows, int mode, double *gpu, char *error, size_t size) {
  qd_op ops[NKT_OPS];
  qd_graph g = {.ops = ops, .max = NKT_OPS, .error = error, .error_size = size};
  if (size)
    *error = 0;
  if (nkt_build(&g, &d->graph, pos, hidden, first, rows, mode)) {
    if (size && !*error)
      fail(error, size, "cannot build the draft graph");
    return -1;
  }
  if (d->input) {
    if (nk_input_stage(d->input, ids, rows))
      return fail(error, size, "cannot stage embedding rows");
  } else if (mode != NKT_IMAGE_FEED)
    memcpy(stage_data(d->graph.ids), ids, rows * sizeof *ids);
  d->valid = pos;
  if (qd_graph_cache_run(&d->graphs, ops, g.count, gpu, error, size))
    return -1;
  d->valid += rows;
  return 0;
}

static int feed(nk_mtp *d, uint32_t pos, uint32_t hidden, uint32_t first,
                const uint32_t *next, uint32_t rows, const qv_prompt *vision, double *gpu,
                char *error, size_t size) {
  for (uint32_t i = 0; i < rows; ++i)
    if (next[i] >= NKT_VOCAB)
      return fail(error, size, "token outside the draft vocabulary");
  if (vision && d->input)
    return fail(error, size, "images need the GGUF companion");
  d->valid = pos;
  uint32_t most = d->input && d->input->capacity < NKT_CHUNK ? d->input->capacity : NKT_CHUNK;
  for (uint32_t i = 0; i < rows; i += most) {
    uint32_t count = rows - i < most ? rows - i : most;
    if (vision && image_embed(&d->graph, vision, pos + i, next + i, count))
      return fail(error, size, "cannot stage image prompt");
    if (run(d, pos + i, hidden, first + i, next + i, count, vision ? NKT_IMAGE_FEED : NKT_FEED,
            gpu, error, size))
      return -1;
  }
  return 0;
}

int nk_mtp_begin(nk_mtp *d, uint32_t first_token, const qv_prompt *vision,
                 double *gpu, char *error, size_t size) {
  if (!d)
    return fail(error, size, "missing draft head");
  memset(stage_data(d->graph.next), 0, NKT_DIM * 2);
  return feed(d, 0, d->graph.next, 0, &first_token, 1, vision, gpu, error, size);
}

int nk_mtp_feed(nk_mtp *d, uint32_t pos, uint32_t hidden, uint32_t first,
                const uint32_t *next, uint32_t rows, const qv_prompt *vision, double *gpu,
                char *error, size_t size) {
  uint32_t at = d ? nkt_position(pos, rows, d->valid, d->graph.cache.cap) : 0;
  if (!at || (rows && (!next || !hidden ||
                       ((uint64_t)first + rows) * NKT_DIM * 2 > stage_length(hidden))))
    return fail(error, size, "invalid prompt pairs");
  return feed(d, at, hidden, first, next, rows, vision, gpu, error, size);
}

int nk_mtp_propose(nk_mtp *d, uint32_t pos, uint32_t hidden, uint32_t first,
                   uint32_t token, uint32_t depth, uint32_t *out, double *gpu,
                   char *error, size_t size) {
  uint32_t at = d ? nkt_position(pos, depth, d->valid, d->graph.cache.cap) : 0;
  if (!at || !depth || depth > 3 || !out || token >= NKT_VOCAB || !hidden ||
      ((uint64_t)first + 1) * NKT_DIM * 2 > stage_length(hidden))
    return fail(error, size, "invalid proposal input");
  for (uint32_t i = 0; i < depth; ++i) {
    if (run(d, at + i, hidden, first, &token, 1, NKT_PROPOSE, gpu, error, size))
      return -1;
    token = *(const uint32_t *)stage_data(d->graph.token);
    if (token >= NKT_VOCAB)
      return fail(error, size, "invalid predicted token");
    out[i] = token;
    hidden = d->graph.next;
    first = 0;
  }
  return 0;
}
