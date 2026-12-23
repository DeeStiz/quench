// DFlash2 checkpoint loader (config.json + model.safetensors) and host-side
// CandidateSelector bilinear transition walk.
//
// The two [248320, 256] BF16 selector codebooks (254 MB combined) sit in a
// read-only host mmap and never consume Metal residency: each draft block
// touches only ~60 KB of codebook rows on CPU (~10 us). All 79 active GPU
// tensors (536 MB) are mapped as two contiguous stage_map_file spans.
#include "dflash.h"
#include "checkpoint.h"
#include "decode_graph.h"
#include "qwen4_config.h"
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
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

typedef struct {
  char *name; // "dflash.<safetensor_key>"
  uint64_t offset, bytes;
  uint32_t handle;
  int host_only; // predecessor_codebook / successor_codebook
} df_tensor;

struct qd_dflash {
  uint32_t vocab_size;
  uint32_t mask_token_id;
  uint32_t tap_layers[QD_DFLASH_TAPS];
  df_tensor *tensors;
  uint32_t count;
  // Host-only read-only mmap covering both selector codebooks.
  void *cb_map;
  size_t cb_map_size;
  const uint16_t *pred_cb; // [vocab_size, 256] BF16
  const uint16_t *succ_cb; // [vocab_size, 256] BF16
};

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

static int by_offset(const void *a, const void *b) {
  const df_tensor *p = a, *q = b;
  return (p->offset > q->offset) - (p->offset < q->offset);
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

static int parse_config(const char *dir, qd_dflash *df, char *error, size_t size) {
  qd_dflash_info info = {0};
  if (qd_dflash_read_config(dir, &info, error, size))
    return -1;
  df->vocab_size = info.vocab_size;
  df->mask_token_id = info.mask_token_id;
  memcpy(df->tap_layers, info.tap_layers, sizeof df->tap_layers);
  return 0;
}

static int copy_aligned(int fd, uint64_t offset, uint64_t bytes) {
  int h = stage_buffer(bytes);
  uint8_t *dst = h < 0 ? NULL : stage_data((unsigned)h);
  if (!dst || qd_weight_read_one(fd, dst, offset, bytes) || stage_seal_buffer((unsigned)h))
    return -1;
  return h;
}

qd_dflash *qd_dflash_open(const char *directory, char *error, size_t error_size) {
  qd_dflash *df = calloc(1, sizeof *df);
  if (!df) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  if (parse_config(directory, df, error, error_size)) {
    qd_dflash_free(df);
    return NULL;
  }
  char path[4096];
  snprintf(path, sizeof path, "%s/model.safetensors", directory);
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    fail(error, error_size, "%s: %s", path, strerror(errno));
    qd_dflash_free(df);
    return NULL;
  }
  struct stat st;
  if (fstat(fd, &st) || st.st_size < 16) {
    fail(error, error_size, "%s: invalid safetensors file", path);
    close(fd);
    qd_dflash_free(df);
    return NULL;
  }
  uint64_t file_size = (uint64_t)st.st_size;
  uint64_t header_len = 0;
  if (read_exact(fd, &header_len, 8, 0) || !header_len ||
      header_len > (64ull << 20) || 8 + header_len > file_size) {
    fail(error, error_size, "%s: invalid safetensors header length", path);
    close(fd);
    qd_dflash_free(df);
    return NULL;
  }
  char *hdr_buf = malloc(header_len + 1);
  if (!hdr_buf || read_exact(fd, hdr_buf, header_len, 8)) {
    free(hdr_buf);
    fail(error, error_size, "%s: cannot read safetensors header", path);
    close(fd);
    qd_dflash_free(df);
    return NULL;
  }
  hdr_buf[header_len] = 0;
  json_error_t je;
  json_t *hdr = json_loadb(hdr_buf, header_len, 0, &je);
  free(hdr_buf);
  if (!json_is_object(hdr)) {
    json_decref(hdr);
    fail(error, error_size, "%s: invalid header JSON: %s", path, je.text);
    close(fd);
    qd_dflash_free(df);
    return NULL;
  }

  uint64_t base = 8 + header_len;
  size_t total = json_object_size(hdr);
  df->tensors = calloc(total ? total : 1, sizeof *df->tensors);
  if (!df->tensors) {
    json_decref(hdr);
    close(fd);
    fail(error, error_size, "out of memory");
    qd_dflash_free(df);
    return NULL;
  }

  uint64_t pred_off = 0, pred_bytes = 0, succ_off = 0, succ_bytes = 0;
  const char *key;
  json_t *val;
  json_object_foreach(hdr, key, val) {
    if (!strcmp(key, "__metadata__"))
      continue;
    const char *raw = !strncmp(key, "model.", 6) ? key + 6 : key;
    uint64_t o0, o1;
    int invalid = qd_draft_range(key, val, file_size - base, &o0, &o1,
                                 error, error_size);
    if (!invalid && !qd_dflash_layout(raw, val))
      invalid = fail(error, error_size, "%s: unexpected DFlash2 shape for %s", path, key);
    if (invalid) {
      json_decref(hdr);
      close(fd);
      qd_dflash_free(df);
      return NULL;
    }
    int is_pred = !strcmp(raw, "candidate_selector.predecessor_codebook");
    int is_succ = !strcmp(raw, "candidate_selector.successor_codebook");
    if (is_pred) {
      pred_off = base + o0;
      pred_bytes = o1 - o0;
    } else if (is_succ) {
      succ_off = base + o0;
      succ_bytes = o1 - o0;
    }
    char *prefixed = malloc(strlen(raw) + 8);
    if (!prefixed) {
      fail(error, error_size, "out of memory");
      json_decref(hdr);
      close(fd);
      qd_dflash_free(df);
      return NULL;
    }
    strcpy(stpcpy(prefixed, "dflash."), raw);
    df->tensors[df->count++] = (df_tensor){
        .name = prefixed,
        .offset = base + o0,
        .bytes = o1 - o0,
        .host_only = is_pred || is_succ,
    };
  }
  json_decref(hdr);

  uint64_t expected_cb = (uint64_t)df->vocab_size * QD_DFLASH_RANK * 2;
  if (pred_bytes != expected_cb || succ_bytes != expected_cb) {
    fail(error, error_size, "%s: missing or wrong-sized selector codebooks", path);
    close(fd);
    qd_dflash_free(df);
    return NULL;
  }

  // Host-only read-only mmap covering both selector codebooks.
  uint64_t page = (uint64_t)getpagesize();
  uint64_t cb_lo = pred_off < succ_off ? pred_off : succ_off;
  uint64_t cb_hi = (pred_off + pred_bytes) > (succ_off + succ_bytes)
                       ? (pred_off + pred_bytes)
                       : (succ_off + succ_bytes);
  uint64_t map_off = cb_lo / page * page;
  size_t map_size = (size_t)(cb_hi - map_off);
  void *mapped = mmap(NULL, map_size, PROT_READ, MAP_SHARED, fd, (off_t)map_off);
  if (mapped == MAP_FAILED) {
    fail(error, error_size, "%s: mmap codebooks: %s", path, strerror(errno));
    close(fd);
    qd_dflash_free(df);
    return NULL;
  }
  df->cb_map = mapped;
  df->cb_map_size = map_size;
  madvise(mapped, map_size, MADV_WILLNEED);
  df->pred_cb = (const uint16_t *)((const uint8_t *)mapped + (pred_off - map_off));
  df->succ_cb = (const uint16_t *)((const uint8_t *)mapped + (succ_off - map_off));

  // Map GPU tensors in contiguous spans via stage_map_file (skips host_only).
  qsort(df->tensors, df->count, sizeof *df->tensors, by_offset);
  const uint64_t limit = 1ull << 30;
  for (uint32_t i = 0; i < df->count;) {
    if (df->tensors[i].host_only) {
      ++i;
      continue;
    }
    uint32_t first = i;
    uint64_t start = df->tensors[i].offset;
    uint64_t end = start + df->tensors[i].bytes;
    for (++i; i < df->count && !df->tensors[i].host_only; ++i) {
      const df_tensor *t = &df->tensors[i];
      if (t->offset != end || t->offset + t->bytes - start / page * page > limit)
        break;
      end = t->offset + t->bytes;
    }
    int backing = -1;
    for (uint32_t j = first; j < i; ++j) {
      df_tensor *t = &df->tensors[j];
      if (t->offset % 16 == 0) {
        if (backing < 0) {
          backing = stage_map_file(fd, start, end - start);
          if (backing < 0) {
            fail(error, error_size, "%s: stage_map_file failed", path);
            close(fd);
            qd_dflash_free(df);
            return NULL;
          }
        }
        int h = stage_mapped_slice((unsigned)backing, t->offset - start, t->bytes);
        if (h < 0) {
          fail(error, error_size, "%s: stage_mapped_slice failed for %s", path, t->name);
          close(fd);
          qd_dflash_free(df);
          return NULL;
        }
        t->handle = (uint32_t)h;
      } else {
        int h = copy_aligned(fd, t->offset, t->bytes);
        if (h < 0) {
          fail(error, error_size, "%s: copy_aligned failed for %s", path, t->name);
          close(fd);
          qd_dflash_free(df);
          return NULL;
        }
        t->handle = (uint32_t)h;
      }
    }
  }
  close(fd);
  return df;
}

void qd_dflash_free(qd_dflash *df) {
  if (!df)
    return;
  if (df->cb_map)
    munmap(df->cb_map, df->cb_map_size);
  for (uint32_t i = 0; i < df->count; ++i)
    free(df->tensors[i].name);
  free(df->tensors);
  free(df);
}

int qd_dflash_bind(qd_model *m, const qd_dflash *df) {
  for (uint32_t i = 0; i < df->count; ++i) {
    if (df->tensors[i].host_only)
      continue;
    if (qd_bind(m, df->tensors[i].name, df->tensors[i].handle, df->tensors[i].bytes))
      return -1;
  }
  qd_model_dflash(m, df->mask_token_id, df->tap_layers);
  return 0;
}

int qd_dflash_use_shortlist(const uint32_t *ids, uint32_t count) {
  uint32_t first = count > QD_DFLASH_SHORT_WINDOW ? count - QD_DFLASH_SHORT_WINDOW : 0;
  for (uint32_t i = first; i < count; ++i)
    if (ids[i] >= QD_DFLASH_SHORT && ids[i] < Q4_VOCAB_IDS - QD_DFLASH_TAIL)
      return 0;
  return 1;
}

uint32_t qd_dflash_shortlist_id(uint32_t row) {
  return row < QD_DFLASH_SHORT ? row : row + (Q4_VOCAB_IDS - QD_DFLASH_SHORT - QD_DFLASH_TAIL);
}

uint32_t qd_dflash_mask_token(const qd_dflash *df) { return df->mask_token_id; }

const uint32_t *qd_dflash_tap_layers(const qd_dflash *df) { return df->tap_layers; }

#if !defined(__aarch64__)
static inline float bf16_to_f32(uint16_t v) {
  union { uint32_t u; float f; } x = {(uint32_t)v << 16};
  return x.f;
}

static inline float bf16_round(float v) {
  union { uint32_t u; float f; } x = {.f = v};
  x.u = (x.u + 0x7fffu + ((x.u >> 16) & 1u)) & 0xffff0000u;
  return x.f;
}
#endif

void qd_dflash_select(const qd_dflash *df, uint32_t anchor_id,
                      const uint32_t *cand_ids, const float *unary_logits,
                      uint32_t topk_stride, const uint16_t *proj_h, int greedy,
                      float temperature, const float *uniforms,
                      uint32_t *draft_ids, float *q_probs, float *slot_conf) {
  qd_dflash_walk(df->vocab_size, df->pred_cb, df->succ_cb, QD_DFLASH_SLOTS,
                 anchor_id, cand_ids, unary_logits, topk_stride, proj_h, greedy,
                 temperature, uniforms, draft_ids, q_probs, slot_conf);
}

void qd_dflash_walk(uint32_t vocab, const uint16_t *pred_cb, const uint16_t *succ_cb,
                    uint32_t slots, uint32_t anchor_id, const uint32_t *cand_ids,
                    const float *unary_logits, uint32_t topk_stride,
                    const uint16_t *proj_h, int greedy, float temperature,
                    const float *uniforms, uint32_t *draft_ids, float *q_probs,
                    float *slot_conf) {
  uint32_t prev_tok = anchor_id < vocab ? anchor_id : 0u;
  float prod[QD_DFLASH_RANK];
  float scores[QD_DFLASH_TOPK];

  for (uint32_t slot = 0; slot < slots; ++slot) {
    const uint16_t *arow = pred_cb + (size_t)prev_tok * QD_DFLASH_RANK;
    const uint16_t *hrow = proj_h + (size_t)slot * QD_DFLASH_RANK;
#if defined(__aarch64__)
    const uint32x4_t round_bias = vdupq_n_u32(0x7fffu);
    const uint32x4_t one_u32 = vdupq_n_u32(1u);
    const uint32x4_t bf16_mask = vdupq_n_u32(0xffff0000u);
    for (uint32_t r = 0; r < QD_DFLASH_RANK; r += 4) {
      float32x4_t af =
          vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(arow + r)), 16));
      float32x4_t hf =
          vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(hrow + r)), 16));
      uint32x4_t u = vreinterpretq_u32_f32(vmulq_f32(af, hf));
      uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), one_u32);
      u = vandq_u32(vaddq_u32(vaddq_u32(u, round_bias), lsb), bf16_mask);
      vst1q_f32(prod + r, vreinterpretq_f32_u32(u));
    }
#else
    for (uint32_t r = 0; r < QD_DFLASH_RANK; ++r)
      prod[r] = bf16_round(bf16_to_f32(arow[r]) * bf16_to_f32(hrow[r]));
#endif

    const uint32_t *cids = cand_ids + (size_t)slot * topk_stride;
    const float *ul = unary_logits + (size_t)slot * topk_stride;
    for (uint32_t c = 0; c < QD_DFLASH_TOPK; ++c) {
      uint32_t cid = cids[c];
      if (cid >= vocab || !isfinite(ul[c])) {
        scores[c] = -INFINITY;
        continue;
      }
      if (c + 1u < QD_DFLASH_TOPK && cids[c + 1u] < vocab)
        __builtin_prefetch(succ_cb + (size_t)cids[c + 1u] * QD_DFLASH_RANK, 0,
                           0);
      const uint16_t *brow = succ_cb + (size_t)cid * QD_DFLASH_RANK;
#if defined(__aarch64__)
      float32x4_t acc = vdupq_n_f32(0.0f);
      for (uint32_t r = 0; r < QD_DFLASH_RANK; r += 4) {
        float32x4_t pv = vld1q_f32(prod + r);
        float32x4_t bv = vreinterpretq_f32_u32(
            vshlq_n_u32(vmovl_u16(vld1_u16(brow + r)), 16));
        acc = vfmaq_f32(acc, pv, bv);
      }
      float s0 = vgetq_lane_f32(acc, 0), s1 = vgetq_lane_f32(acc, 1);
      float s2 = vgetq_lane_f32(acc, 2), s3 = vgetq_lane_f32(acc, 3);
      scores[c] = ul[c] + (s0 + s1) + (s2 + s3);
#else
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (uint32_t r = 0; r < QD_DFLASH_RANK; r += 4) {
        s0 += prod[r] * bf16_to_f32(brow[r]);
        s1 += prod[r + 1] * bf16_to_f32(brow[r + 1]);
        s2 += prod[r + 2] * bf16_to_f32(brow[r + 2]);
        s3 += prod[r + 3] * bf16_to_f32(brow[r + 3]);
      }
      scores[c] = ul[c] + (s0 + s1) + (s2 + s3);
#endif
    }

    uint32_t pick = 0;
    double weights[QD_DFLASH_TOPK] = {0};
    if (greedy) {
      float best = -INFINITY;
      for (uint32_t c = 0; c < QD_DFLASH_TOPK; ++c) {
        if (isnan(scores[c])) {
          pick = c;
          break;
        }
        if (scores[c] > best) {
          best = scores[c];
          pick = c;
        }
      }
      if (q_probs) {
        for (uint32_t c = 0; c < QD_DFLASH_TOPK; ++c)
          q_probs[slot * QD_DFLASH_TOPK + c] = c == pick ? 1.f : 0.f;
      }
    } else {
      float t = temperature > 1e-5f ? temperature : 1e-5f;
      float peak = -INFINITY;
      for (uint32_t c = 0; c < QD_DFLASH_TOPK; ++c)
        if (scores[c] > peak)
          peak = scores[c];
      double sum = 0.0;
      for (uint32_t c = 0; c < QD_DFLASH_TOPK; ++c) {
        weights[c] = isfinite(scores[c]) ? exp((double)(scores[c] - peak) / (double)t) : 0.0;
        sum += weights[c];
      }
      double inv = sum > 0.0 ? 1.0 / sum : 0.0;
      for (uint32_t c = 0; c < QD_DFLASH_TOPK; ++c) {
        weights[c] *= inv;
        if (q_probs)
          q_probs[slot * QD_DFLASH_TOPK + c] = (float)weights[c];
      }
      double u = (double)uniforms[slot];
      pick = QD_DFLASH_TOPK - 1;
      for (uint32_t c = 0; c < QD_DFLASH_TOPK; ++c) {
        if ((u -= weights[c]) < 0.0) {
          pick = c;
          break;
        }
      }
    }

    if (slot_conf) {
      float peak1 = -INFINITY;
      for (uint32_t c = 0; c < QD_DFLASH_TOPK; ++c)
        if (scores[c] > peak1)
          peak1 = scores[c];
      // Expected T=1 confidence under the proposal, independent of this
      // slot's draw. Later slots can still depend on this draw.
      double sum1 = 0.0, confidence = 0.0;
      if (isfinite(peak1)) {
        for (uint32_t c = 0; c < QD_DFLASH_TOPK; ++c) {
          double wc =
              isfinite(scores[c]) ? exp((double)(scores[c] - peak1)) : 0.0;
          sum1 += wc;
          confidence += wc * (greedy ? (double)(c == pick) : weights[c]);
        }
      }
      slot_conf[slot] = sum1 > 0.0 ? (float)(confidence / sum1) : 0.0f;
    }

    uint32_t chosen = cids[pick];
    draft_ids[slot] = chosen < vocab ? chosen : 0u;
    prev_tok = draft_ids[slot];
  }
}

uint32_t qd_dflash_choose_rows(const float *slot_conf, uint32_t max_rows,
                               uint32_t pre_rows, int sampling) {
  if (max_rows <= 3)
    return max_rows;
  if (max_rows > QD_DFLASH_BLOCK)
    max_rows = QD_DFLASH_BLOCK;
  // Measured M5 Max relative block cost (invariant across short and 11k ctx):
  //   T(R) / T(3) ~= 1.0 + 0.082 * (R - 3)
  // Re-encoding a different prewarmed verification width adds ~0.020 * T(3).
  // Under rejection sampling (min(1, p/q)), low-confidence tail picks still
  // accept ~15-25% of the time, so lift the floor slightly when sampling.
  return qd_verify_width(slot_conf, 3, max_rows, pre_rows, sampling,
                         0.82, 0.082, 0.020);
}
