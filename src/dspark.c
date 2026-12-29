// Reusable DSpark block-diffusion + Markov RNN speculative drafter.
// See dspark.h for interface and dspark.metal for GPU kernels.
#include "dspark.h"
#include "affine_format.h"
#include "checkpoint.h"
#include "dspark_gguf.h"
#include "stage_device.h"
#include "verify_width.h"
#include "weight_read.h"

#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
  DS_FOLD_ROW_BYTES = QD_DSPARK_FOLD_BYTES, // 256 int8 + 8 half scales (16-B aligned)
};

typedef struct {
  int is_local;
  uint32_t dflare_norm, input_norm, post_norm;
  uint32_t q_proj, k_proj, v_proj, k_proj_ctx, v_proj_ctx, o_proj;
  uint32_t q_norm, k_norm, k_norm_ctx;
  uint32_t gate_proj, up_proj, down_proj;
  uint32_t k_cache, v_cache;
} ds_layer;

typedef struct {
  char *name;
  uint64_t offset, bytes;
  uint32_t handle;
  int need_16b;
} ds_tensor;

struct qd_dspark {
  uint32_t hidden, inter, num_layers, n_heads, n_kv, head_dim;
  uint32_t vocab_size, unpadded_vocab, block_size, rank;
  uint32_t window, capacity, max_rows, padded_max_rows;
  uint32_t num_taps, tap_ids[QD_DSPARK_MAX_TAPS];
  int kv_cache_q4;
  uint32_t packed; // 0: BF16 projections, else their type in the GGUF file (QD_TYPE_GGML + type)
  float eps, rope_theta;
  // Precomputed BF16-rounded softmax(fuse_weight)[row][tap]:
  // rows 0..num_layers-1 for draft layers, row num_layers for markov_head.
  float alpha[QD_DSPARK_MAX_LAYERS + 1][QD_DSPARK_MAX_TAPS];

  // Weights:
  uint32_t mask_embed, norm;
  ds_layer layer[QD_DSPARK_MAX_LAYERS];
  uint32_t mh_dflare_norm, mh_markov_w1, mh_rnn_w, mh_rnn_b;
  uint32_t mh_hidden_w, mh_hidden_b;

  // One-time GPU-folded LM head bias weights:
  uint32_t fold_q8;   // [unpadded_vocab, 272 B]
  uint32_t fold_bias; // [unpadded_vocab] BF16

  // Persistent GPU scratch & I/O buffers:
  uint32_t dummy, vocab_seen;
  uint32_t taps;        // [max_rows, 4, H] BF16
  uint32_t last_taps;   // [1, 4, H] BF16
  uint32_t ctx_mix;     // [padded_max_rows, H] BF16
  uint32_t ctx_k;       // [padded_max_rows, n_kv*128] BF16
  uint32_t ctx_v;       // [padded_max_rows, n_kv*128] BF16
  uint32_t blk_x;       // [B, H] BF16
  uint32_t blk_res_a;   // [B, H] BF16
  uint32_t blk_res_b;   // [B, H] BF16
  uint32_t blk_norm;    // [B, H] BF16
  uint32_t blk_q_raw;   // [B, n_heads*128] BF16
  uint32_t blk_k_raw;   // [B, n_kv*128] BF16
  uint32_t blk_q_rot;   // [B, n_heads*128] BF16
  uint32_t blk_k_blk;   // [B, n_kv*128] BF16
  uint32_t blk_v_blk;   // [B, n_kv*128] BF16
  uint32_t blk_attn;    // [B, n_heads*128] BF16
  uint32_t blk_o;       // [B, H] BF16
  uint32_t blk_mlp;     // [B, inter] BF16
  uint32_t attn_part;   // [B * n_heads * 64 * 130] float
  uint32_t pred_x;      // [7, H] BF16
  uint32_t base_logits; // [7, unpadded_vocab] BF16
  uint32_t f_rnn;       // [H] BF16
  uint32_t markov_ctx;  // [7, 3*rank] float
  uint32_t state_a;     // [rank] BF16
  uint32_t state_b;     // [rank] BF16
  uint32_t latent;      // [rank] BF16
  uint32_t greedy_p1;   // [256] float4
  uint32_t draft_logits;// [unpadded_vocab] BF16 (sampling mode)
  uint32_t topk_p1_v, topk_p1_i, topk_p1_b;
  uint32_t topk_v, topk_i, topk_meta;
  uint32_t draft_ids;   // [8] uint32 (0=anchor, 1..7=drafts)
  uint32_t slot_conf;   // [7] float
  uint32_t q_ids;       // [7 * 64] uint32
  uint32_t q_probs;     // [7 * 64] float
};

static int fail(char *error, size_t size, const char *fmt, ...) {
  if (size) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
  }
  return -1;
}

static inline uint32_t f32_bits(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return u;
}

static inline float bf16_to_f32(uint16_t v) {
  union { uint32_t u; float f; } x = {(uint32_t)v << 16};
  return x.f;
}

static inline float bf16_round(float v) {
  union { uint32_t u; float f; } x = {.f = v};
  x.u = (x.u + 0x7fffu + ((x.u >> 16) & 1u)) & 0xffff0000u;
  return x.f;
}

static int read_exact(int fd, void *buf, size_t n, uint64_t off) {
  for (size_t done = 0; done < n;) {
    ssize_t r = pread(fd, (char *)buf + done, n - done, (off_t)(off + done));
    if (r < 0 && errno == EINTR)
      continue;
    if (r <= 0)
      return -1;
    done += (size_t)r;
  }
  return 0;
}

static int by_offset(const void *a, const void *b) {
  const ds_tensor *p = a, *q = b;
  return (p->offset > q->offset) - (p->offset < q->offset);
}

static int by_name(const void *a, const void *b) {
  return strcmp(((const ds_tensor *)a)->name, ((const ds_tensor *)b)->name);
}

static int find_t(const ds_tensor *tbl, uint32_t n, const char *fmt,
                  uint32_t *out, char *error, size_t esz, ...) {
  char name[256];
  va_list ap;
  va_start(ap, esz);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  ds_tensor key = {.name = name};
  const ds_tensor *f = bsearch(&key, tbl, n, sizeof *tbl, by_name);
  if (!f)
    return fail(error, esz, "missing DSpark tensor %s", name);
  *out = f->handle;
  return 0;
}

static uint32_t alloc_zero(size_t bytes, char *error, size_t esz) {
  int h = stage_buffer(bytes);
  if (h < 0) {
    fail(error, esz, "cannot allocate DSpark buffer (%zu B)", bytes);
    return 0;
  }
  return (uint32_t)h;
}

static int copy_aligned(int fd, uint64_t offset, uint64_t bytes) {
  int h = stage_buffer(bytes);
  uint8_t *dst = h < 0 ? NULL : stage_data((unsigned)h);
  if (!dst || qd_weight_read_one(fd, dst, offset, bytes) || stage_seal_buffer((unsigned)h))
    return -1;
  return h;
}

static void take_config(qd_dspark *ds, const qd_dspark_config *cfg) {
  ds->hidden = cfg->hidden, ds->inter = cfg->inter, ds->num_layers = cfg->num_layers;
  ds->n_heads = cfg->n_heads, ds->n_kv = cfg->n_kv, ds->head_dim = cfg->head_dim;
  ds->vocab_size = cfg->vocab_size, ds->unpadded_vocab = cfg->unpadded_vocab;
  ds->block_size = cfg->block_size, ds->rank = cfg->rank, ds->window = cfg->window;
  ds->num_taps = cfg->num_taps, ds->eps = cfg->eps, ds->rope_theta = cfg->rope_theta;
  memcpy(ds->tap_ids, cfg->tap_ids, sizeof ds->tap_ids);
  for (uint32_t i = 0; i < QD_DSPARK_MAX_LAYERS; ++i)
    ds->layer[i].is_local = cfg->is_local[i];
}

static int parse_config(const char *directory, qd_dspark *ds, qd_dspark_config *cfg,
                        const qd_dspark_lm *lm, char *error, size_t esz) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t je;
  json_t *root = json_load_file(path, 0, &je);
  if (!root)
    return 1; // absent or unreadable -> let caller handle
  int status = qd_dspark_decode_config(root, cfg, lm, error, esz);
  json_decref(root);
  if (!status)
    take_config(ds, cfg);
  return status;
}

static int run_fold(qd_dspark *ds, const qd_dspark_lm *lm, char *error,
                    size_t esz) {
  uint32_t V = ds->unpadded_vocab, H = ds->hidden, R = ds->rank;
  ds->fold_q8 = alloc_zero((size_t)V * DS_FOLD_ROW_BYTES, error, esz);
  ds->fold_bias = alloc_zero((size_t)V * 2u, error, esz);
  if (!ds->fold_q8 || !ds->fold_bias)
    return -1;

  uint32_t begin = stage_op_count();
  // Op 0: NAX 16x32x16 Q4 lm_head @ hidden_out.weight -> Q8-g32 fold_q8
  {
    const uint32_t bufs[5] = {lm->w, lm->s, lm->b, ds->mh_hidden_w, ds->fold_q8};
    const uint32_t params[8] = {V, H, R, DS_FOLD_ROW_BYTES, 0, 0, 0, 0};
    uint32_t rmask = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3);
    if (stage_op_with_read_mask("dspark_fold_q4_lm_head_q8", bufs, 5, params,
                                (V + 63u) / 64u, R / 32u, 1, 128, rmask) < 0) {
      stage_truncate_ops(begin);
      return fail(error, esz, "cannot encode dspark_fold_q4_lm_head_q8");
    }
  }
  // Op 1: Q4 lm_head @ hidden_out.bias -> fold_bias (reusing quant_affine_q4_r1)
  {
    const uint32_t bufs[5] = {ds->mh_hidden_b, lm->w, lm->s, lm->b, ds->fold_bias};
    const uint32_t params[8] = {H, V, 0, 0, 0, 0, 0, 0};
    uint32_t rmask = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3);
    if (stage_op_with_read_mask("quant_affine_q4_r1", bufs, 5, params,
                                (V + 3u) / 4u, 1, 1, 64, rmask) < 0) {
      stage_truncate_ops(begin);
      return fail(error, esz, "cannot encode DSpark fold_bias");
    }
  }
  const uint8_t barrier[2] = {0, 0}; // independent writes -> run concurrently!
  double w = stage_run_mask(begin, begin + 2u, barrier);
  stage_truncate_ops(begin);
  if (w < 0)
    return fail(error, esz, "DSpark LM-head fold GPU dispatch failed");
  return 0;
}

// Finds every tensor by its name in mtp.safetensors.
static int bind_names(qd_dspark *ds, ds_tensor *tbl, uint32_t count, char *error,
                      size_t error_size) {
  qsort(tbl, count, sizeof *tbl, by_name);
  int err = 0;
  err |= find_t(tbl, count, "mask_embed", &ds->mask_embed, error, error_size);
  err |= find_t(tbl, count, "norm.weight", &ds->norm, error, error_size);
  err |= find_t(tbl, count, "markov_head.dflare_norm.weight",
                &ds->mh_dflare_norm, error, error_size);
  err |= find_t(tbl, count, "markov_head.markov_w1.weight",
                &ds->mh_markov_w1, error, error_size);
  err |= find_t(tbl, count, "markov_head.rnn_proj.weight",
                &ds->mh_rnn_w, error, error_size);
  err |= find_t(tbl, count, "markov_head.rnn_proj.bias",
                &ds->mh_rnn_b, error, error_size);
  if (!ds->fold_q8) { // a GGUF file has the folded head instead
    err |= find_t(tbl, count, "markov_head.hidden_out.weight",
                  &ds->mh_hidden_w, error, error_size);
    err |= find_t(tbl, count, "markov_head.hidden_out.bias",
                  &ds->mh_hidden_b, error, error_size);
  }

  for (uint32_t l = 0; l < ds->num_layers && !err; ++l) {
    ds_layer *dl = &ds->layer[l];
    err |= find_t(tbl, count, "layers.%u.dflare_norm.weight",
                  &dl->dflare_norm, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.input_layernorm.weight",
                  &dl->input_norm, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.post_attention_layernorm.weight",
                  &dl->post_norm, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.self_attn.q_proj.weight",
                  &dl->q_proj, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.self_attn.k_proj.weight",
                  &dl->k_proj, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.self_attn.v_proj.weight",
                  &dl->v_proj, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.self_attn.k_proj_ctx.weight",
                  &dl->k_proj_ctx, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.self_attn.v_proj_ctx.weight",
                  &dl->v_proj_ctx, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.self_attn.o_proj.weight",
                  &dl->o_proj, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.self_attn.q_norm.weight",
                  &dl->q_norm, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.self_attn.k_norm.weight",
                  &dl->k_norm, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.self_attn.k_norm_ctx.weight",
                  &dl->k_norm_ctx, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.mlp.gate_proj.weight",
                  &dl->gate_proj, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.mlp.up_proj.weight",
                  &dl->up_proj, error, error_size, l);
    err |= find_t(tbl, count, "layers.%u.mlp.down_proj.weight",
                  &dl->down_proj, error, error_size, l);
  }
  return err;
}

// Maps or copies mtp.safetensors.
static int load_sidecar(qd_dspark *ds, const char *path, const qd_dspark_config *cfg,
                        char *error, size_t error_size) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    fail(error, error_size, "%s: %s", path, strerror(errno));
    return -1;
  }
  struct stat st;
  if (fstat(fd, &st) || st.st_size < 16) {
    fail(error, error_size, "%s: invalid safetensors file", path);
    close(fd);
    return -1;
  }
  uint64_t file_size = (uint64_t)st.st_size;
  uint64_t hdr_len = 0;
  if (read_exact(fd, &hdr_len, 8, 0) || !hdr_len || hdr_len > (16ull << 20) ||
      8 + hdr_len > file_size) {
    fail(error, error_size, "%s: invalid header length", path);
    close(fd);
    return -1;
  }
  char *hdr_buf = malloc(hdr_len + 1);
  if (!hdr_buf || read_exact(fd, hdr_buf, hdr_len, 8)) {
    free(hdr_buf);
    fail(error, error_size, "%s: cannot read header", path);
    close(fd);
    return -1;
  }
  hdr_buf[hdr_len] = 0;
  json_error_t je;
  json_t *hdr = json_loadb(hdr_buf, hdr_len, 0, &je);
  free(hdr_buf);
  if (!json_is_object(hdr)) {
    json_decref(hdr);
    fail(error, error_size, "%s: invalid header JSON: %s", path, je.text);
    close(fd);
    return -1;
  }

  uint64_t base = 8 + hdr_len;
  size_t total = json_object_size(hdr);
  ds_tensor *tbl = calloc(total ? total : 1, sizeof *tbl);
  uint32_t count = 0;
  uint64_t fuse_off = 0, fuse_bytes = 0;
  if (!tbl) {
    json_decref(hdr);
    close(fd);
    fail(error, error_size, "out of memory");
    return -1;
  }

  const char *key;
  json_t *val;
  int parse_err = 0;
  json_object_foreach(hdr, key, val) {
    if (!strcmp(key, "__metadata__"))
      continue;
    uint64_t o0, o1;
    int invalid = qd_draft_range(key, val, file_size - base, &o0, &o1,
                                 error, error_size);
    if (!invalid && !qd_dspark_layout(cfg, key, val))
      invalid = fail(error, error_size, "%s: unexpected DSpark shape for %s", path, key);
    if (invalid) {
      parse_err = 1;
      break;
    }
    if (!strcmp(key, "fuse_weight")) {
      fuse_off = base + o0;
      fuse_bytes = o1 - o0;
      continue;
    }
    int need_16b = strstr(key, ".k_proj_ctx.weight") != NULL ||
                   strstr(key, ".v_proj_ctx.weight") != NULL;
    char *copy = strdup(key);
    if (!copy) {
      fail(error, error_size, "out of memory");
      parse_err = 1;
      break;
    }
    tbl[count++] = (ds_tensor){
        .name = copy,
        .offset = base + o0,
        .bytes = o1 - o0,
        .need_16b = need_16b,
    };
  }
  json_decref(hdr);

  // Read & precompute BF16-rounded softmax(fuse_weight) on CPU.
  uint64_t expect_fuse = (uint64_t)(ds->num_layers + 1u) * ds->num_taps * 2u;
  if (!parse_err && fuse_bytes != expect_fuse) {
    fail(error, error_size, "%s: invalid fuse_weight size", path);
    parse_err = 1;
  }
  if (!parse_err) {
    uint16_t raw[(QD_DSPARK_MAX_LAYERS + 1) * QD_DSPARK_MAX_TAPS];
    if (read_exact(fd, raw, (size_t)expect_fuse, fuse_off)) {
      fail(error, error_size, "%s: cannot read fuse_weight", path);
      parse_err = 1;
    } else {
      for (uint32_t r = 0; r <= ds->num_layers; ++r) {
        float vals[QD_DSPARK_MAX_TAPS];
        float mx = -INFINITY;
        for (uint32_t t = 0; t < ds->num_taps; ++t) {
          vals[t] = bf16_to_f32(raw[r * ds->num_taps + t]);
          if (vals[t] > mx)
            mx = vals[t];
        }
        float sum = 0.0f;
        for (uint32_t t = 0; t < ds->num_taps; ++t) {
          vals[t] = expf(vals[t] - mx);
          sum += vals[t];
        }
        for (uint32_t t = 0; t < ds->num_taps; ++t)
          ds->alpha[r][t] = bf16_round(vals[t] / sum);
      }
    }
  }

  // Zero-copy mmap all 8-byte-aligned tensors in contiguous spans; only copy
  // the 6 small k/v_proj_ctx weights if misaligned mod 16 (for NAX prefill).
  if (!parse_err) {
    qsort(tbl, count, sizeof *tbl, by_offset);
    uint64_t page = (uint64_t)getpagesize();
    const uint64_t limit = 1ull << 30;
    for (uint32_t i = 0; i < count && !parse_err;) {
      uint32_t first = i;
      uint64_t start = tbl[i].offset;
      uint64_t end = start + tbl[i].bytes;
      for (++i; i < count; ++i) {
        if (tbl[i].offset != end ||
            tbl[i].offset + tbl[i].bytes - start / page * page > limit)
          break;
        end = tbl[i].offset + tbl[i].bytes;
      }
      int backing = -1;
      for (uint32_t j = first; j < i && !parse_err; ++j) {
        uint64_t align = tbl[j].need_16b ? 16u : 8u;
        if (tbl[j].offset % align == 0) {
          if (backing < 0) {
            backing = stage_map_file(fd, start, end - start);
            if (backing < 0) {
              fail(error, error_size, "%s: stage_map_file failed", path);
              parse_err = 1;
              break;
            }
          }
          int h = stage_mapped_slice((unsigned)backing, tbl[j].offset - start,
                                     tbl[j].bytes);
          if (h < 0) {
            fail(error, error_size, "%s: stage_mapped_slice failed for %s",
                 path, tbl[j].name);
            parse_err = 1;
            break;
          }
          tbl[j].handle = (uint32_t)h;
        } else {
          int h = copy_aligned(fd, tbl[j].offset, tbl[j].bytes);
          if (h < 0) {
            fail(error, error_size, "%s: copy_aligned failed for %s",
                 path, tbl[j].name);
            parse_err = 1;
            break;
          }
          tbl[j].handle = (uint32_t)h;
        }
      }
    }
  }
  close(fd);

  if (!parse_err)
    parse_err = bind_names(ds, tbl, count, error, error_size);
  for (uint32_t i = 0; i < count; ++i)
    free(tbl[i].name);
  free(tbl);

  return parse_err ? -1 : 0;
}

// markov_w2 has hidden_out multiplied by the target's head before it was quantized,
// so there is nothing to compute. Its rows get the codes run_fold would write.
static int load_fold(qd_dspark *ds, int fd, const qg_file *g, const qg_tensor *t) {
  enum { ROWS = 4096 };
  const uint32_t V = ds->unpadded_vocab, R = ds->rank;
  uint8_t *out = stage_data(ds->fold_q8);
  uint16_t *rows = malloc((size_t)ROWS * R * sizeof *rows);
  int status = out && rows ? 0 : -1;
  for (uint32_t v = 0; !status && v < V; v += ROWS) {
    uint32_t n = V - v < ROWS ? V - v : ROWS;
    status = qd_dspark_gguf_read(fd, g, t, (uint64_t)v * R, (uint64_t)n * R, rows);
    for (uint32_t i = 0; !status && i < n; ++i)
      qd_dspark_fold_row(rows + (size_t)i * R, out + (size_t)(v + i) * DS_FOLD_ROW_BYTES);
  }
  free(rows);
  return status;
}

// A tensor of the GGUF file in BF16, in a buffer of its own.
static int load_copy(int fd, const qg_file *g, const qg_tensor *t, uint64_t count) {
  int h = stage_buffer(count * 2);
  return h >= 0 && stage_data((unsigned)h) &&
                 !qd_dspark_gguf_read(fd, g, t, 0, count, stage_data((unsigned)h))
             ? h
             : -1;
}

static int load_gguf(qd_dspark *ds, const qd_dspark_gguf *f, char *error, size_t error_size) {
  const qg_file *g = f->gguf;
  const uint32_t n = (uint32_t)qg_tensor_count(g);
  char (*names)[64] = calloc(n, sizeof *names);
  ds_tensor *tbl = calloc(n, sizeof *tbl);
  int fd = open(qg_path(g), O_RDONLY | O_CLOEXEC), failed = !names || !tbl || fd < 0;
  uint32_t count = 0;
  if (failed)
    fail(error, error_size, "cannot open %s", qg_path(g));
  memcpy(ds->alpha, f->alpha, sizeof ds->alpha);
  ds->packed = f->type == QG_TYPE_BF16 ? 0 : QD_TYPE_GGML + f->type;
  ds->fold_q8 = failed ? 0 : alloc_zero((size_t)ds->unpadded_vocab * DS_FOLD_ROW_BYTES, error,
                                        error_size);
  failed |= !ds->fold_q8;
  for (uint32_t i = 0; !failed && i < n; ++i) {
    const qg_tensor *t = qg_tensor_at(g, i);
    qd_dspark_use use;
    int h = -1;
    failed = qd_dspark_gguf_name(t->name, names[count], &use);
    if (failed || use == QD_DSPARK_CHECKED)
      continue;
    if (use == QD_DSPARK_HEAD) {
      failed = load_fold(ds, fd, g, t);
    } else if (use == QD_DSPARK_COPY || use == QD_DSPARK_HEAD_BIAS) {
      h = load_copy(fd, g, t, t->elements);
      if (use == QD_DSPARK_HEAD_BIAS && h >= 0)
        ds->fold_bias = (uint32_t)h;
    } else if (use == QD_DSPARK_MASK) {
      // Training gave each slot a row of its own, and the published ones are the same.
      h = load_copy(fd, g, t, t->elements);
      const uint16_t *rows = h < 0 ? NULL : stage_data((unsigned)h);
      for (uint32_t r = 1; rows && r < ds->block_size - 1u; ++r)
        if (memcmp(rows, rows + (size_t)r * ds->hidden, ds->hidden * sizeof *rows)) {
          fail(error, error_size, "%s: Quench needs the same mask_embd for every slot", qg_path(g));
          failed = 1;
          rows = NULL;
        }
    } else {
      int file = stage_map_file(fd, qg_data_offset(g) + t->offset, t->bytes);
      h = file < 0 ? -1 : stage_mapped_slice((unsigned)file, 0, t->bytes);
    }
    if (!failed && use != QD_DSPARK_HEAD && h < 0)
      failed = 1;
    if (failed && !error[0])
      fail(error, error_size, "%s: cannot load %s", qg_path(g), t->name);
    if (!failed && *names[count]) {
      tbl[count] = (ds_tensor){.name = names[count], .handle = (uint32_t)h};
      ++count;
    }
  }
  if (!failed)
    failed = bind_names(ds, tbl, count, error, error_size);
  if (fd >= 0)
    close(fd);
  free(tbl);
  free(names);
  return failed ? -1 : 0;
}

static int allocate(qd_dspark *ds, char *error, size_t error_size) {
  // Allocate DSpark context KV caches and fixed workspace buffers.
  uint32_t H = ds->hidden, B = ds->block_size, V = ds->unpadded_vocab;
  uint32_t Q = ds->n_heads * ds->head_dim, KV = ds->n_kv * ds->head_dim;
  uint32_t glob_rb = ds->kv_cache_q4 ? 80u : 256u;
  for (uint32_t l = 0; l < ds->num_layers; ++l) {
    size_t sz = ds->layer[l].is_local
                    ? (size_t)ds->n_kv * ds->window * 256u
                    : (size_t)ds->n_kv * ds->capacity * glob_rb;
    ds->layer[l].k_cache = alloc_zero(sz, error, error_size);
    ds->layer[l].v_cache = alloc_zero(sz, error, error_size);
    if (!ds->layer[l].k_cache || !ds->layer[l].v_cache)
      return -1;
  }

  uint32_t slots = B - 1u;
  ds->taps = alloc_zero((size_t)ds->max_rows * ds->num_taps * H * 2u, error, error_size);
  ds->last_taps = alloc_zero((size_t)ds->num_taps * H * 2u, error, error_size);
  ds->ctx_mix = alloc_zero((size_t)ds->padded_max_rows * H * 2u, error, error_size);
  ds->ctx_k = alloc_zero((size_t)ds->padded_max_rows * KV * 2u, error, error_size);
  ds->ctx_v = alloc_zero((size_t)ds->padded_max_rows * KV * 2u, error, error_size);
  ds->blk_x = alloc_zero((size_t)B * H * 2u, error, error_size);
  ds->blk_res_a = alloc_zero((size_t)B * H * 2u, error, error_size);
  ds->blk_res_b = alloc_zero((size_t)B * H * 2u, error, error_size);
  ds->blk_norm = alloc_zero((size_t)B * H * 2u, error, error_size);
  ds->blk_q_raw = alloc_zero((size_t)B * Q * 2u, error, error_size);
  ds->blk_k_raw = alloc_zero((size_t)B * KV * 2u, error, error_size);
  ds->blk_q_rot = alloc_zero((size_t)B * Q * 2u, error, error_size);
  ds->blk_k_blk = alloc_zero((size_t)B * KV * 2u, error, error_size);
  ds->blk_v_blk = alloc_zero((size_t)B * KV * 2u, error, error_size);
  ds->blk_attn = alloc_zero((size_t)B * Q * 2u, error, error_size);
  ds->blk_o = alloc_zero((size_t)B * H * 2u, error, error_size);
  ds->blk_mlp = alloc_zero((size_t)B * ds->inter * 2u, error, error_size);
  ds->attn_part = alloc_zero((size_t)B * ds->n_heads * 64u * 130u * 4u, error, error_size);
  ds->pred_x = alloc_zero((size_t)slots * H * 2u, error, error_size);
  ds->base_logits = alloc_zero((size_t)slots * V * 2u, error, error_size);
  ds->f_rnn = alloc_zero((size_t)H * 2u, error, error_size);
  ds->markov_ctx = alloc_zero((size_t)slots * 3u * ds->rank * 4u, error, error_size);
  ds->state_a = alloc_zero((size_t)ds->rank * 2u, error, error_size);
  ds->state_b = alloc_zero((size_t)ds->rank * 2u, error, error_size);
  ds->latent = alloc_zero((size_t)ds->rank * 2u, error, error_size);
  ds->greedy_p1 = alloc_zero(256u * 16u, error, error_size);
  ds->draft_logits = alloc_zero((size_t)V * 2u, error, error_size);
  ds->topk_p1_v = alloc_zero(64u * 64u * 4u, error, error_size);
  ds->topk_p1_i = alloc_zero(64u * 64u * 4u, error, error_size);
  ds->topk_p1_b = alloc_zero(64u * 4u, error, error_size);
  ds->topk_v = alloc_zero(64u * 4u, error, error_size);
  ds->topk_i = alloc_zero(64u * 4u, error, error_size);
  ds->topk_meta = alloc_zero(64u, error, error_size);
  ds->draft_ids = alloc_zero((size_t)B * 4u, error, error_size);
  ds->slot_conf = alloc_zero((size_t)slots * 4u, error, error_size);
  ds->q_ids = alloc_zero((size_t)slots * QD_DSPARK_TOPK * 4u, error, error_size);
  ds->q_probs = alloc_zero((size_t)slots * QD_DSPARK_TOPK * 4u, error, error_size);

  if (!ds->taps || !ds->last_taps || !ds->ctx_mix || !ds->ctx_k || !ds->ctx_v ||
      !ds->blk_x || !ds->blk_res_a || !ds->blk_res_b || !ds->blk_norm ||
      !ds->blk_q_raw || !ds->blk_k_raw || !ds->blk_q_rot || !ds->blk_k_blk ||
      !ds->blk_v_blk || !ds->blk_attn || !ds->blk_o || !ds->blk_mlp ||
      !ds->attn_part || !ds->pred_x || !ds->base_logits || !ds->f_rnn ||
      !ds->markov_ctx || !ds->state_a || !ds->state_b || !ds->latent ||
      !ds->greedy_p1 || !ds->draft_logits || !ds->topk_p1_v || !ds->topk_p1_i ||
      !ds->topk_p1_b || !ds->topk_v || !ds->topk_i || !ds->topk_meta ||
      !ds->draft_ids || !ds->slot_conf || !ds->q_ids || !ds->q_probs)
    return -1;
  return 0;
}

qd_dspark *qd_dspark_open(const char *directory, const qd_dspark_lm *lm,
                          const qd_dspark_init *init, char *error,
                          size_t error_size) {
  if (error_size)
    error[0] = 0;
  char path[4096];
  snprintf(path, sizeof path, "%s/mtp.safetensors", directory);
  const int gguf = qd_dspark_wants_gguf(directory);
  if (!gguf && access(path, R_OK) != 0)
    return NULL; // optional sidecar absent

  qd_dspark *ds = calloc(1, sizeof *ds);
  if (!ds) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  qd_dspark_config cfg = {0};
  qd_dspark_gguf file = {0};
  int status = gguf ? qd_dspark_gguf_open(&file, directory, lm, error, error_size)
                    : parse_config(directory, ds, &cfg, lm, error, error_size);
  if (gguf && !status)
    take_config(ds, &file.config);

  ds->kv_cache_q4 = init->kv_cache_q4;
  ds->capacity = init->capacity;
  ds->max_rows = init->max_rows > ds->block_size ? init->max_rows : ds->block_size;
  ds->padded_max_rows = (ds->max_rows + 63u) & ~63u;
  ds->dummy = init->dummy;
  ds->vocab_seen = init->vocab_seen;

  if (!status)
    status = gguf ? load_gguf(ds, &file, error, error_size)
                  : load_sidecar(ds, path, &cfg, error, error_size);
  qd_dspark_gguf_close(&file);
  if (status || allocate(ds, error, error_size) ||
      (!gguf && run_fold(ds, lm, error, error_size))) {
    free(ds);
    return NULL;
  }
  return ds;
}

void qd_dspark_free(qd_dspark *ds) { free(ds); }

uint32_t qd_dspark_block_size(const qd_dspark *ds) { return ds->block_size; }
uint32_t qd_dspark_num_taps(const qd_dspark *ds) { return ds->num_taps; }
const uint32_t *qd_dspark_tap_ids(const qd_dspark *ds) { return ds->tap_ids; }
uint32_t qd_dspark_window(const qd_dspark *ds) { return ds->window; }
uint32_t qd_dspark_taps_buf(const qd_dspark *ds) { return ds->taps; }
uint32_t qd_dspark_draft_ids_buf(const qd_dspark *ds) { return ds->draft_ids; }
uint32_t qd_dspark_slot_conf_buf(const qd_dspark *ds) { return ds->slot_conf; }
uint32_t qd_dspark_q_ids_buf(const qd_dspark *ds) { return ds->q_ids; }
uint32_t qd_dspark_q_probs_buf(const qd_dspark *ds) { return ds->q_probs; }

const char *const *qd_dspark_kernels(uint32_t *count) {
  static const char *const k[] = {
      "dspark_capture_tap",
      "dspark_dflare_mix_norm",
      "dspark_build_block_input",
      "dspark_add_rmsnorm",
      "dspark_final_norm_pred",
      "dspark_qk_norm_rope",
      "dspark_k_norm_rope_append_bf16",
      "dspark_k_norm_rope_append_q4",
      "dspark_fold_q4_lm_head_q8",
      "dspark_markov_context",
      "dspark_markov_rnn_step",
      "dspark_markov_vocab_greedy_p1",
      "dspark_markov_vocab_greedy_p2",
      "dspark_markov_vocab_logits",
      "dspark_sample_topk",
      "quant_affine_q4_nax",
      "quant_bf16_linear_small",
      "quant_bf16_glu_small",
      "quant_bf16_linear_nax",
      "quant_bf16_glu_nax",
      "dflash_bf16_linear_large",
      "kv_decode_gqa_d128_bidir_bf16",
      "kv_decode_gqa_d128_bidir_q4",
      "kv_decode_gqa3_d128_bidir_bf16",
      "kv_decode_gqa3_d128_bidir_q4",
      "kv_decode_gqa3_d128_bidir_direct_bf16",
      "kv_decode_gqa3_d128_bidir_direct_q4",
      "kv_decode_multirow_d128_bidir_direct_bf16",
      "kv_decode_multirow_d128_bidir_direct_q4",
      "kv_decode_reduce_d128",
  };
  *count = (uint32_t)(sizeof k / sizeof *k);
  return k;
}

void qd_dspark_reset(qd_dspark *ds) {
  if (!ds)
    return;
  void *lt = stage_data(ds->last_taps);
  if (lt)
    memset(lt, 0, (size_t)ds->num_taps * ds->hidden * 2u);
}

// ---- Graph emission helpers ------------------------------------------------

static int add_op(qd_op *ops, uint32_t *count, uint32_t max_ops,
                  const char *kernel, const uint32_t *bufs, uint8_t nbuf,
                  const uint32_t *params, uint32_t nparam, uint32_t gx,
                  uint32_t gy, uint32_t gz, uint32_t width) {
  if (*count >= max_ops)
    return -1;
  qd_op *o = &ops[(*count)++];
  memset(o, 0, sizeof *o);
  o->kernel = kernel;
  o->count = nbuf;
  memcpy(o->buffers, bufs, nbuf * sizeof(uint32_t));
  if (params && nparam)
    memcpy(o->params, params, nparam * sizeof(uint32_t));
  o->groups[0] = gx;
  o->groups[1] = gy;
  o->groups[2] = gz;
  o->width = width;
  return 0;
}

// y[rows, n] = x W^T for a projection of the draft layers. Up to a block of rows runs on
// the kernels that need no padding.
static int project(const qd_dspark *ds, uint32_t x, uint32_t w, uint32_t k, uint32_t n,
                   uint32_t rows, uint32_t y, qd_op *ops, uint32_t *count, uint32_t max_ops) {
  if (!ds->packed)
    return add_op(ops, count, max_ops, "quant_bf16_linear_nax", (const uint32_t[]){x, w, y}, 3,
                  (const uint32_t[]){k, n, rows}, 3, (n + 31u) / 32u, 1, 1, 128);
  qd_op op = {0};
  if (qd_affine_project(qd_affine_packed(ds->packed), k, n, rows, &op))
    return -1;
  return add_op(ops, count, max_ops, op.kernel, (const uint32_t[]){x, w, w, w, y}, 5, op.params, 6,
                op.groups[0], op.groups[1], op.groups[2], op.width);
}

#define DS_B(...) ((const uint32_t[]){__VA_ARGS__})
#define DS_P(...) ((const uint32_t[]){__VA_ARGS__})
#define DS_EMIT(k, bufs, params, gx, gy, gz, w)                                \
  do {                                                                         \
    if (add_op(ops, count, max_ops, (k), bufs,                                 \
               (uint8_t)(sizeof(bufs) / sizeof(uint32_t)), params,             \
               (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy),      \
               (gz), (w)))                                                     \
      return -1;                                                               \
  } while (0)

int qd_dspark_emit_capture(const qd_dspark *ds, uint32_t src_buf, uint32_t rows,
                           uint32_t tap_idx, qd_op *ops, uint32_t *count,
                           uint32_t max_ops) {
  DS_EMIT("dspark_capture_tap", DS_B(src_buf, ds->taps),
          DS_P(rows, tap_idx, ds->num_taps, ds->hidden), 1, rows, 1, 256);
  return 0;
}

int qd_dspark_emit_commit(const qd_dspark *ds, uint32_t start_pos, uint32_t rows,
                          uint32_t row_off, int skip_local, qd_op *ops,
                          uint32_t *count, uint32_t max_ops) {
  if (!rows)
    return 0;
  uint32_t H = ds->hidden, KV = ds->n_kv * ds->head_dim;
  uint32_t eps_u = f32_bits(ds->eps), theta_u = f32_bits(ds->rope_theta);

  // Copy last committed row's 4 taps -> ds->last_taps for Markov f_rnn.
  uint32_t last_row = row_off + rows - 1u;
  uint32_t tap_elems = ds->num_taps * H;
  DS_EMIT("ink_copy_bf16", DS_B(ds->taps, ds->last_taps),
          DS_P(tap_elems, 1, 0, last_row), (tap_elems + 255u) / 256u, 1, 1, 256);

  for (uint32_t l = 0; l < ds->num_layers; ++l) {
    const ds_layer *dl = &ds->layer[l];
    if (dl->is_local && skip_local)
      continue;
    // Skip local rows older than the sliding window within a huge chunk.
    uint32_t l_off = row_off, l_pos = start_pos, l_rows = rows;
    if (dl->is_local && l_rows > ds->window) {
      uint32_t skip = l_rows - ds->window;
      l_off += skip;
      l_pos += skip;
      l_rows = ds->window;
    }

    DS_EMIT("dspark_dflare_mix_norm",
            DS_B(ds->taps, dl->dflare_norm, ds->ctx_mix),
            DS_P(l_rows, H, l_off, eps_u, f32_bits(ds->alpha[l][0]),
                 f32_bits(ds->alpha[l][1]), f32_bits(ds->alpha[l][2]),
                 f32_bits(ds->alpha[l][3])),
            1, l_rows, 1, 256);

    if (ds->packed) {
      if (project(ds, ds->ctx_mix, dl->k_proj_ctx, H, KV, l_rows, ds->ctx_k, ops, count, max_ops) ||
          project(ds, ds->ctx_mix, dl->v_proj_ctx, H, KV, l_rows, ds->ctx_v, ops, count, max_ops))
        return -1;
    } else if (l_rows <= 16u) {
      DS_EMIT("quant_bf16_linear_small",
              DS_B(ds->ctx_mix, dl->k_proj_ctx, ds->ctx_k),
              DS_P(H, KV, l_rows), (KV + 7u) / 8u, (l_rows + 7u) / 8u, 1, 128);
      DS_EMIT("quant_bf16_linear_small",
              DS_B(ds->ctx_mix, dl->v_proj_ctx, ds->ctx_v),
              DS_P(H, KV, l_rows), (KV + 7u) / 8u, (l_rows + 7u) / 8u, 1, 128);
    } else {
      uint32_t padded = (l_rows + 63u) & ~63u;
      DS_EMIT("dflash_bf16_linear_large",
              DS_B(ds->ctx_mix, dl->k_proj_ctx, ds->ctx_k),
              DS_P(H, KV, padded), KV / 64u, padded / 64u, 1, 128);
      DS_EMIT("dflash_bf16_linear_large",
              DS_B(ds->ctx_mix, dl->v_proj_ctx, ds->ctx_v),
              DS_P(H, KV, padded), KV / 64u, padded / 64u, 1, 128);
    }

    int use_q4 = !dl->is_local && ds->kv_cache_q4;
    uint32_t cap = dl->is_local ? ds->window : ds->capacity;
    DS_EMIT(use_q4 ? "dspark_k_norm_rope_append_q4"
                   : "dspark_k_norm_rope_append_bf16",
            DS_B(ds->ctx_k, ds->ctx_v, dl->k_norm_ctx, dl->k_cache, dl->v_cache),
            DS_P(l_rows, l_pos, cap, ds->n_kv, (uint32_t)dl->is_local, eps_u,
                 theta_u),
            ds->n_kv, l_rows, 1, 32);
  }
  return 0;
}

int qd_dspark_emit_draft(const qd_dspark *ds, uint32_t anchor_embed_buf,
                         uint32_t prefix_len, uint32_t draft_count,
                         const qd_dspark_lm *lm,
                         const qd_dspark_sample *sampling, qd_op *ops,
                         uint32_t *count, uint32_t max_ops) {
  if (!draft_count || draft_count >= ds->block_size)
    return -1;
  uint32_t H = ds->hidden, B = ds->block_size, V = ds->unpadded_vocab;
  uint32_t Q = ds->n_heads * ds->head_dim, KV = ds->n_kv * ds->head_dim;
  uint32_t eps_u = f32_bits(ds->eps), theta_u = f32_bits(ds->rope_theta);
  uint32_t scale_u = f32_bits(1.0f / sqrtf((float)ds->head_dim));

  // 1. Assemble [B=8, H] input: row 0 = anchor_embed, rows 1..7 = mask_embed.
  DS_EMIT("dspark_build_block_input",
          DS_B(anchor_embed_buf, ds->mask_embed, ds->blk_x), DS_P(H, B),
          ((H >> 2) + 255u) / 256u, B, 1, 256);

  // 2. Run all 3 bidirectional DSpark transformer layers over full block B=8.
  uint32_t cur_res = ds->blk_res_a;
  uint32_t alt_res = ds->blk_res_b;
  for (uint32_t l = 0; l < ds->num_layers; ++l) {
    const ds_layer *dl = &ds->layer[l];
    // Input residual add + RMSNorm -> blk_norm, residual -> alt_res (or cur_res on l==0)
    uint32_t res_in = (l == 0) ? ds->blk_x : cur_res;
    uint32_t res_mid = (l == 0) ? cur_res : alt_res;
    DS_EMIT("dspark_add_rmsnorm",
            DS_B(ds->blk_x, res_in, dl->input_norm, ds->blk_norm, res_mid),
            DS_P(B, H, eps_u, (uint32_t)(l > 0)), 1, B, 1, 256);

    // Block Q/K/V projections (8B-aligned NAX 16x32x16, concurrent!).
    if (project(ds, ds->blk_norm, dl->q_proj, H, Q, B, ds->blk_q_raw, ops, count, max_ops) ||
        project(ds, ds->blk_norm, dl->k_proj, H, KV, B, ds->blk_k_raw, ops, count, max_ops) ||
        project(ds, ds->blk_norm, dl->v_proj, H, KV, B, ds->blk_v_blk, ops, count, max_ops))
      return -1;

    // Block Q/K RMSNorm + NeoX RoPE at offset = prefix_len.
    DS_EMIT("dspark_qk_norm_rope",
            DS_B(ds->blk_q_raw, ds->blk_k_raw, dl->q_norm, dl->k_norm,
                 ds->blk_q_rot, ds->blk_k_blk),
            DS_P(B, prefix_len, ds->n_heads, ds->n_kv, eps_u, theta_u),
            ds->n_heads + ds->n_kv, B, 1, 32);

    // Bidirectional GQA-fused attention over context KV + block KV.
    // GQA=3 specializes in registers (0 spills, L2 reuse across all B rows);
    // arbitrary GQA ratios fall back to generic kv_decode_gqa_d128_bidir_*.
    int use_q4 = !dl->is_local && ds->kv_cache_q4;
    uint32_t cap = dl->is_local ? ds->window : ds->capacity;
    uint32_t win = dl->is_local ? ds->window : 0u;
    uint32_t eff_ctx = (win && prefix_len > win) ? win : prefix_len;
    int gqa3 = (ds->n_heads == ds->n_kv * 3u);
    if (eff_ctx <= 256u) {
      if (gqa3) {
        DS_EMIT(use_q4 ? "kv_decode_gqa3_d128_bidir_direct_q4"
                       : "kv_decode_gqa3_d128_bidir_direct_bf16",
                DS_B(ds->blk_q_rot, dl->k_cache, dl->v_cache, ds->blk_k_blk,
                     ds->blk_v_blk, ds->blk_attn),
                DS_P(prefix_len, cap, 1u, ds->n_heads | (B << 16), ds->n_kv,
                     win, 0, scale_u),
                ds->n_kv, B, 1, 128);
      } else {
        uint32_t blk_tiles = (B + 3u) / 4u;
        DS_EMIT(use_q4 ? "kv_decode_multirow_d128_bidir_direct_q4"
                       : "kv_decode_multirow_d128_bidir_direct_bf16",
                DS_B(ds->blk_q_rot, dl->k_cache, dl->v_cache, ds->blk_k_blk,
                     ds->blk_v_blk, ds->blk_attn),
                DS_P(prefix_len, cap, 1u, ds->n_heads | (B << 16), ds->n_kv,
                     win, 0, scale_u),
                ds->n_heads, blk_tiles, 1, 128);
      }
    } else {
      uint32_t parts = eff_ctx < 512u    ? 8u
                       : eff_ctx < 4096u ? 16u
                       : eff_ctx < 16384u ? 32u
                                          : 64u;
      const char *kname = gqa3
                              ? (use_q4 ? "kv_decode_gqa3_d128_bidir_q4"
                                        : "kv_decode_gqa3_d128_bidir_bf16")
                              : (use_q4 ? "kv_decode_gqa_d128_bidir_q4"
                                        : "kv_decode_gqa_d128_bidir_bf16");
      DS_EMIT(kname,
              DS_B(ds->blk_q_rot, dl->k_cache, dl->v_cache, ds->blk_k_blk,
                   ds->blk_v_blk, ds->dummy, ds->attn_part),
              DS_P(prefix_len, cap, parts, ds->n_heads | (B << 16), ds->n_kv,
                   win, 0, scale_u),
              ds->n_kv, B, parts, 128);
      DS_EMIT("kv_decode_reduce_d128",
              DS_B(ds->attn_part, ds->dummy, ds->blk_attn),
              DS_P(parts, ds->n_heads), ds->n_heads, B, 1, 128);
    }

    // Attention O projection (8B-aligned NAX 16x32x16).
    if (project(ds, ds->blk_attn, dl->o_proj, Q, H, B, ds->blk_o, ops, count, max_ops))
      return -1;

    // Post-attention residual add + RMSNorm -> blk_norm, residual -> res_end.
    uint32_t res_end = (res_mid == ds->blk_res_a) ? ds->blk_res_b : ds->blk_res_a;
    DS_EMIT("dspark_add_rmsnorm",
            DS_B(ds->blk_o, res_mid, dl->post_norm, ds->blk_norm, res_end),
            DS_P(B, H, eps_u, 1u), 1, B, 1, 256);

    // Fused SwiGLU + down projection -> blk_x (8B-aligned NAX 16x32x16).
    if (ds->packed) {
      const uint32_t gate = dl->gate_proj, up = dl->up_proj;
      qd_op op = {0};
      if (qd_affine_swiglu(qd_affine_packed(ds->packed), H, ds->inter, B, &op) ||
          add_op(ops, count, max_ops, op.kernel,
                 DS_B(ds->blk_norm, gate, gate, gate, ds->blk_mlp, up, up, up), 8, op.params, 6,
                 op.groups[0], op.groups[1], op.groups[2], op.width))
        return -1;
    } else {
      DS_EMIT("quant_bf16_glu_nax",
              DS_B(ds->blk_norm, dl->gate_proj, dl->up_proj, ds->blk_mlp),
              DS_P(H, ds->inter, B), (ds->inter + 31u) / 32u, 1, 1, 128);
    }
    if (project(ds, ds->blk_mlp, dl->down_proj, ds->inter, H, B, ds->blk_x, ops, count, max_ops))
      return -1;

    cur_res = res_end;
    alt_res = (cur_res == ds->blk_res_a) ? ds->blk_res_b : ds->blk_res_a;
  }

  // 3. Final norm on prediction rows [1 .. draft_count] -> pred_x [0 .. draft_count-1].
  DS_EMIT("dspark_final_norm_pred",
          DS_B(ds->blk_x, cur_res, ds->norm, ds->pred_x),
          DS_P(draft_count, H, eps_u), 1, draft_count, 1, 256);

  // 4. Batched base logits from target Q4 lm_head (softcap=0) AND Markov f_rnn/context.
  // Coalesced 4-SG M5 Max NAX Q4 GEMM for batched [1..7, V] base logits!
  if (lm->logits) {
    if (lm->logits(lm->context, ds->pred_x, draft_count, ds->base_logits, ops, count, max_ops))
      return -1;
  } else {
    DS_EMIT("quant_affine_q4_nax",
            DS_B(ds->pred_x, lm->w, lm->s, lm->b, ds->base_logits),
            DS_P(H, V, draft_count, 0), (V + 31u) / 32u, 1, 1, 128);
  }

  uint32_t mr = ds->num_layers;
  DS_EMIT("dspark_dflare_mix_norm",
          DS_B(ds->last_taps, ds->mh_dflare_norm, ds->f_rnn),
          DS_P(1, H, 0, eps_u, f32_bits(ds->alpha[mr][0]),
               f32_bits(ds->alpha[mr][1]), f32_bits(ds->alpha[mr][2]),
               f32_bits(ds->alpha[mr][3])),
          1, 1, 1, 256);

  DS_EMIT("dspark_markov_context",
          DS_B(ds->pred_x, ds->f_rnn, ds->mh_rnn_w, ds->mh_rnn_b, ds->markov_ctx),
          DS_P(H, ds->rank, draft_count), (3u * ds->rank + 3u) / 4u, 1, 1, 128);

  // 5. Sequential Markov RNN steps (all inside the same command buffer!).
  uint32_t rnn_stride = 2u * ds->rank + 2u * H;
  uint32_t cap_u = f32_bits(lm->logit_cap);
  for (uint32_t step = 0; step < draft_count; ++step) {
    uint32_t s_in = (step & 1u) ? ds->state_b : ds->state_a;
    uint32_t s_out = (step & 1u) ? ds->state_a : ds->state_b;
    DS_EMIT("dspark_markov_rnn_step",
            DS_B(ds->draft_ids, ds->mh_markov_w1, ds->mh_rnn_w, ds->markov_ctx,
                 s_in, s_out, ds->latent),
            DS_P(step, ds->rank, rnn_stride), (ds->rank + 3u) / 4u, 1, 1, 128);

    if (!sampling) {
      DS_EMIT("dspark_markov_vocab_greedy_p1",
              DS_B(ds->base_logits, ds->fold_q8, ds->fold_bias, ds->latent,
                   ds->greedy_p1),
              DS_P(V, step, cap_u, DS_FOLD_ROW_BYTES), 256, 1, 1, 128);
      DS_EMIT("dspark_markov_vocab_greedy_p2",
              DS_B(ds->greedy_p1, ds->draft_ids, ds->slot_conf), DS_P(step, V),
              1, 1, 1, 256);
    } else {
      DS_EMIT("dspark_markov_vocab_logits",
              DS_B(ds->base_logits, ds->fold_q8, ds->fold_bias, ds->latent,
                   ds->draft_logits),
              DS_P(V, step, cap_u, DS_FOLD_ROW_BYTES), (V + 15u) / 16u, 1, 1,
              128);
      DS_EMIT("vocab_topk_pass1",
              DS_B(ds->draft_logits, ds->vocab_seen, ds->topk_p1_v,
                   ds->topk_p1_i, ds->topk_p1_b),
              DS_P(V, 64, 0, 0), 64, 1, 1, 256);
      DS_EMIT("vocab_topk_pass2",
              DS_B(ds->topk_p1_v, ds->topk_p1_i, ds->topk_p1_b, ds->topk_v,
                   ds->topk_i, ds->topk_meta),
              DS_P(64, 0), 1, 1, 1, 256);
      DS_EMIT("dspark_sample_topk",
              DS_B(ds->topk_v, ds->topk_i, ds->draft_ids, ds->q_ids, ds->q_probs,
                   ds->slot_conf),
              DS_P(step, V, f32_bits(sampling->temperature), sampling->top_k,
                   f32_bits(sampling->top_p), f32_bits(sampling->min_p),
                   f32_bits(sampling->uniforms[step])),
              1, 1, 1, 64);
    }
  }
  return 0;
}

// ---- Snapshot & parking state persistence ----------------------------------

uint64_t qd_dspark_local_bytes(const qd_dspark *ds) {
  if (!ds)
    return 0;
  uint64_t total = (uint64_t)ds->num_taps * ds->hidden * 2u; // last_taps
  uint64_t one = (uint64_t)ds->n_kv * ds->window * 256u;
  for (uint32_t l = 0; l < ds->num_layers; ++l)
    if (ds->layer[l].is_local)
      total += 2u * one;
  return total;
}

void qd_dspark_copy_local(const qd_dspark *ds, uint8_t *buf, int save) {
  if (!ds || !buf)
    return;
  uint8_t *p = buf;
  size_t lt_sz = (size_t)ds->num_taps * ds->hidden * 2u;
  void *lt = stage_data(ds->last_taps);
  if (save)
    memcpy(p, lt, lt_sz);
  else
    memcpy(lt, p, lt_sz);
  p += lt_sz;

  size_t one = (size_t)ds->n_kv * ds->window * 256u;
  for (uint32_t l = 0; l < ds->num_layers; ++l) {
    if (!ds->layer[l].is_local)
      continue;
    void *k = stage_data(ds->layer[l].k_cache);
    void *v = stage_data(ds->layer[l].v_cache);
    if (save) {
      memcpy(p, k, one); p += one;
      memcpy(p, v, one); p += one;
    } else {
      memcpy(k, p, one); p += one;
      memcpy(v, p, one); p += one;
    }
  }
}

uint64_t qd_dspark_global_bytes(const qd_dspark *ds, uint32_t len) {
  if (!ds || !len)
    return 0;
  uint64_t rb = ds->kv_cache_q4 ? 80u : 256u;
  uint64_t total = 0;
  for (uint32_t l = 0; l < ds->num_layers; ++l)
    if (!ds->layer[l].is_local)
      total += 2u * (uint64_t)ds->n_kv * len * rb;
  return total;
}

void qd_dspark_copy_global(const qd_dspark *ds, uint8_t *buf, uint32_t len,
                           int save) {
  if (!ds || !buf || !len)
    return;
  uint32_t rb = ds->kv_cache_q4 ? 80u : 256u;
  size_t head_stride = (size_t)ds->capacity * rb;
  size_t copy_bytes = (size_t)len * rb;
  uint8_t *p = buf;
  for (uint32_t l = 0; l < ds->num_layers; ++l) {
    if (ds->layer[l].is_local)
      continue;
    uint8_t *kb = stage_data(ds->layer[l].k_cache);
    uint8_t *vb = stage_data(ds->layer[l].v_cache);
    for (uint32_t h = 0; h < ds->n_kv; ++h) {
      if (save) {
        memcpy(p, kb + h * head_stride, copy_bytes); p += copy_bytes;
        memcpy(p, vb + h * head_stride, copy_bytes); p += copy_bytes;
      } else {
        memcpy(kb + h * head_stride, p, copy_bytes); p += copy_bytes;
        memcpy(vb + h * head_stride, p, copy_bytes); p += copy_bytes;
      }
    }
  }
}

// ---- Adaptive verify block sizing ------------------------------------------

uint32_t qd_dspark_choose_rows(const float *slot_conf, uint32_t max_rows,
                               uint32_t pre_rows, int sampling) {
  if (max_rows <= 2u)
    return max_rows;
  if (max_rows > QD_DSPARK_MAX_BLOCK)
    max_rows = QD_DSPARK_MAX_BLOCK;
  // On 128-expert top-8 MoE (Inkling-2-Mini), measured round cost T(R) is
  // nearly linear in R: T(R) / T(3) ~= 1.0 + 0.14 * (R - 3) for R in 2..8.
  // Allow dropping down to R=2 when slot 1 confidence is low.
  return qd_verify_width(slot_conf, 2, max_rows, pre_rows, sampling,
                         0.85, 0.14, 0.025);
}
