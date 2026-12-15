// Repack the pinned LTX-2.5 GGUF transformer into MLX affine safetensors.
// Pure CPU (multi-threaded), zero GPU usage, atomic output publication.
#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
  GGML_F32 = 0,
  GGML_F16 = 1,
  GGML_Q4_K = 12,
  GGML_Q5_K = 13,
  GGML_Q6_K = 14,
  GGML_BF16 = 30
};

typedef struct __attribute__((packed)) {
  uint16_t d, dmin;
  uint8_t scales[12];
  uint8_t qs[128];
} block_q4_K;

typedef struct __attribute__((packed)) {
  uint16_t d, dmin;
  uint8_t scales[12];
  uint8_t qh[32];
  uint8_t qs[128];
} block_q5_K;

typedef struct __attribute__((packed)) {
  uint8_t ql[128];
  uint8_t qh[64];
  int8_t scales[16];
  uint16_t d;
} block_q6_K;

static float f16_to_f32(uint16_t h) {
  _Float16 v;
  memcpy(&v, &h, sizeof v);
  return (float)v;
}

static uint16_t f32_to_f16(float f) {
  if (f > 65504.f) f = 65504.f;
  if (f < -65504.f) f = -65504.f;
  _Float16 v = (_Float16)f;
  uint16_t h;
  memcpy(&h, &v, sizeof h);
  return h;
}

static uint16_t f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof u);
  if ((u & 0x7fffffffu) > 0x7f800000u)
    return (uint16_t)((u >> 16) | 0x0040u);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d,
                                    uint8_t *m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

static void dequant_row_q4_K(const uint8_t *src, float *dst, size_t k) {
  const block_q4_K *x = (const block_q4_K *)src;
  size_t nb = k / 256;
  for (size_t i = 0; i < nb; i++) {
    const uint8_t *q = x[i].qs;
    float d = f16_to_f32(x[i].d);
    float min = f16_to_f32(x[i].dmin);
    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < 256; j += 64) {
      get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
      float d1 = d * sc, m1 = min * m;
      get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
      float d2 = d * sc, m2 = min * m;
      for (int l = 0; l < 32; l++)
        *dst++ = d1 * (float)(q[l] & 0xF) - m1;
      for (int l = 0; l < 32; l++)
        *dst++ = d2 * (float)(q[l] >> 4) - m2;
      q += 32;
      is += 2;
    }
  }
}

static void dequant_row_q5_K(const uint8_t *src, float *dst, size_t k) {
  const block_q5_K *x = (const block_q5_K *)src;
  size_t nb = k / 256;
  for (size_t i = 0; i < nb; i++) {
    const uint8_t *ql = x[i].qs;
    const uint8_t *qh = x[i].qh;
    float d = f16_to_f32(x[i].d);
    float min = f16_to_f32(x[i].dmin);
    int is = 0;
    uint8_t sc, m;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
      get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
      float d1 = d * sc, m1 = min * m;
      get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
      float d2 = d * sc, m2 = min * m;
      for (int l = 0; l < 32; l++)
        *dst++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
      for (int l = 0; l < 32; l++)
        *dst++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
      ql += 32;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
  }
}

static void dequant_row_q6_K(const uint8_t *src, float *dst, size_t k) {
  const block_q6_K *x = (const block_q6_K *)src;
  size_t nb = k / 256;
  for (size_t i = 0; i < nb; i++) {
    float d = f16_to_f32(x[i].d);
    const uint8_t *ql = x[i].ql;
    const uint8_t *qh = x[i].qh;
    const int8_t *sc = x[i].scales;
    for (int n = 0; n < 256; n += 128) {
      for (int l = 0; l < 32; l++) {
        int is = l / 16;
        int q1 = ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        int q3 = ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        dst[l + 0] = d * sc[is + 0] * q1;
        dst[l + 32] = d * sc[is + 2] * q2;
        dst[l + 64] = d * sc[is + 4] * q3;
        dst[l + 96] = d * sc[is + 6] * q4;
      }
      dst += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

static size_t ggml_row_bytes(uint32_t type, size_t k) {
  switch (type) {
  case GGML_F32: return k * 4;
  case GGML_F16:
  case GGML_BF16: return k * 2;
  case GGML_Q4_K: return (k / 256) * sizeof(block_q4_K);
  case GGML_Q5_K: return (k / 256) * sizeof(block_q5_K);
  case GGML_Q6_K: return (k / 256) * sizeof(block_q6_K);
  default: return 0;
  }
}

static void dequant_row(uint32_t type, const uint8_t *src, float *dst,
                        size_t k) {
  if (type == GGML_F32) {
    memcpy(dst, src, k * sizeof(float));
  } else if (type == GGML_F16) {
    const uint16_t *h = (const uint16_t *)src;
    for (size_t i = 0; i < k; i++)
      dst[i] = f16_to_f32(h[i]);
  } else if (type == GGML_BF16) {
    const uint16_t *b = (const uint16_t *)src;
    for (size_t i = 0; i < k; i++)
      dst[i] = bf16_to_f32(b[i]);
  } else if (type == GGML_Q4_K) {
    dequant_row_q4_K(src, dst, k);
  } else if (type == GGML_Q5_K) {
    dequant_row_q5_K(src, dst, k);
  } else if (type == GGML_Q6_K) {
    dequant_row_q6_K(src, dst, k);
  }
}

// Quantize one row of length k (multiple of 64) to MLX affine group_size=64.
static void quantize_row_affine(const float *row, size_t k, int bits,
                                uint32_t *qout, uint16_t *sout,
                                uint16_t *bout) {
  const float qmax = (float)((1u << bits) - 1u);
  const size_t groups = k / 64;
  for (size_t g = 0; g < groups; g++) {
    const float *x = row + g * 64;
    float lo = x[0], hi = x[0];
    for (int i = 1; i < 64; i++) {
      if (x[i] < lo) lo = x[i];
      if (x[i] > hi) hi = x[i];
    }
    uint16_t b16 = f32_to_f16(lo);
    float b = f16_to_f32(b16);
    float span = hi - b;
    float s_raw = span > 0.f ? span / qmax : 1.f;
    uint16_t s16 = f32_to_f16(s_raw);
    float s = f16_to_f32(s16);
    if (s == 0.f) {
      s16 = f32_to_f16(1.f);
      s = 1.f;
    }
    sout[g] = s16;
    bout[g] = b16;
    float inv_s = 1.f / s;
    uint8_t codes[64];
    for (int i = 0; i < 64; i++) {
      float qf = rintf((x[i] - b) * inv_s);
      if (qf < 0.f) qf = 0.f;
      if (qf > qmax) qf = qmax;
      codes[i] = (uint8_t)qf;
    }
    if (bits == 4) {
      uint32_t *w = qout + g * 8;
      for (int i = 0; i < 8; i++) {
        uint32_t word = 0;
        for (int j = 0; j < 8; j++)
          word |= ((uint32_t)codes[i * 8 + j] << (4 * j));
        w[i] = word;
      }
    } else { // bits == 6: 64 codes = 384 bits = 12 uint32 words
      uint32_t *w = qout + g * 12;
      memset(w, 0, 12 * sizeof(uint32_t));
      for (int i = 0; i < 64; i++) {
        int bit = 6 * i;
        int wi = bit / 32, sh = bit % 32;
        uint32_t c = codes[i];
        w[wi] |= c << sh;
        if (sh > 26)
          w[wi + 1] |= c >> (32 - sh);
      }
    }
  }
}

typedef struct {
  char name[256];
  uint32_t ndim;
  uint64_t dims[4];
  uint32_t ggml_type;
  uint64_t offset;
  int pack_bits; // 0 = dense (F32 or BF16), 4 or 6 = MLX affine g64
  bool save_bf16;
} GgufTensor;

typedef struct {
  const uint8_t *base;
  const GgufTensor *t;
  uint32_t *qout;
  uint16_t *sout;
  uint16_t *bout;
  uint16_t *bf16out;
  size_t rows, cols, row_bytes;
  int tid, nthreads;
} WorkerArgs;

static void *pack_worker(void *arg) {
  WorkerArgs *a = arg;
  float *tmp = malloc(a->cols * sizeof(float));
  if (!tmp)
    abort();
  size_t r0 = (a->rows * (size_t)a->tid) / (size_t)a->nthreads;
  size_t r1 = (a->rows * (size_t)(a->tid + 1)) / (size_t)a->nthreads;
  size_t qwords = a->t->pack_bits ? (a->cols * (size_t)a->t->pack_bits) / 32 : 0;
  size_t groups = a->cols / 64;
  for (size_t r = r0; r < r1; r++) {
    const uint8_t *src = a->base + r * a->row_bytes;
    dequant_row(a->t->ggml_type, src, tmp, a->cols);
    if (a->t->pack_bits) {
      quantize_row_affine(tmp, a->cols, a->t->pack_bits,
                          a->qout + r * qwords, a->sout + r * groups,
                          a->bout + r * groups);
    } else {
      uint16_t *dst = a->bf16out + r * a->cols;
      for (size_t c = 0; c < a->cols; c++)
        dst[c] = f32_to_bf16(tmp[c]);
    }
  }
  free(tmp);
  return NULL;
}

typedef struct {
  char name[280];
  const char *dtype;
  int ndim;
  uint64_t shape[4];
  uint64_t start, end;
} StEntry;

static uint64_t read_u64(const uint8_t **p) {
  uint64_t v;
  memcpy(&v, *p, 8);
  *p += 8;
  return v;
}
static uint32_t read_u32(const uint8_t **p) {
  uint32_t v;
  memcpy(&v, *p, 4);
  *p += 4;
  return v;
}
static void skip_gguf_str(const uint8_t **p, char *out, size_t cap) {
  uint64_t n = read_u64(p);
  if (out && cap) {
    size_t c = n < cap - 1 ? (size_t)n : cap - 1;
    memcpy(out, *p, c);
    out[c] = '\0';
  }
  *p += n;
}

static bool is_sensitive(const char *name) {
  return strstr(name, ".audio_") != NULL ||
         strstr(name, "audio_to_video_attn") != NULL ||
         strstr(name, "video_to_audio_attn") != NULL ||
         strstr(name, ".to_v.weight") != NULL ||
         strstr(name, ".ff.net.2.weight") != NULL;
}

static void write_all(int fd, const void *buf, size_t n) {
  const uint8_t *p = buf;
  while (n) {
    ssize_t w = write(fd, p, n);
    if (w <= 0) {
      perror("write");
      exit(1);
    }
    p += w;
    n -= (size_t)w;
  }
}

static void pad64(int fd, uint64_t *cursor) {
  uint64_t rem = (*cursor) & 63u;
  if (!rem) return;
  uint8_t zeros[64] = {0};
  uint64_t add = 64u - rem;
  write_all(fd, zeros, (size_t)add);
  *cursor += add;
}

int main(int argc, char **argv) {
  if (argc != 3 ||
      (strcmp(argv[1], "q4") && strcmp(argv[1], "q6") &&
       strcmp(argv[1], "mixed"))) {
    fprintf(stderr, "usage: quench-ltx-mlx-pack q4|q6|mixed LTX_MODEL_DIR\n");
    return 2;
  }
  const char *mode = argv[1];
  const char *dir = argv[2];
  char in_path[PATH_MAX], out_path[PATH_MAX], pay_path[PATH_MAX],
      tmp_path[PATH_MAX];
  snprintf(in_path, sizeof in_path,
           "%s/ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf", dir);
  snprintf(out_path, sizeof out_path,
           "%s/ltx-2.5-22b-distilled-mlx-%s.safetensors", dir, mode);
  snprintf(pay_path, sizeof pay_path, "%s/.ltx-mlx-%s.payload.tmp", dir, mode);
  snprintf(tmp_path, sizeof tmp_path, "%s/.ltx-mlx-%s.out.tmp", dir, mode);

  int infd = open(in_path, O_RDONLY);
  if (infd < 0) {
    perror(in_path);
    return 1;
  }
  struct stat st;
  if (fstat(infd, &st) != 0) {
    perror("fstat");
    return 1;
  }
  size_t fsize = (size_t)st.st_size;
  const uint8_t *map = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, infd, 0);
  if (map == MAP_FAILED) {
    perror("mmap");
    return 1;
  }

  const uint8_t *p = map;
  if (memcmp(p, "GGUF", 4) != 0) {
    fprintf(stderr, "Not a GGUF file\n");
    return 1;
  }
  p += 4;
  uint32_t ver = read_u32(&p);
  uint64_t n_tensors = read_u64(&p);
  uint64_t n_kv = read_u64(&p);
  (void)ver;
  for (uint64_t i = 0; i < n_kv; i++) {
    skip_gguf_str(&p, NULL, 0);
    uint32_t kind = read_u32(&p);
    if (kind == 8) skip_gguf_str(&p, NULL, 0);
    else if (kind == 4 || kind == 5 || kind == 6) p += 4;
    else if (kind == 7) p += 1;
    else if (kind == 10 || kind == 11 || kind == 12) p += 8;
    else {
      fprintf(stderr, "Unsupported GGUF metadata kind %u\n", kind);
      return 1;
    }
  }

  GgufTensor *tensors = calloc(n_tensors, sizeof(GgufTensor));
  size_t kept = 0;
  for (uint64_t i = 0; i < n_tensors; i++) {
    GgufTensor t = {0};
    skip_gguf_str(&p, t.name, sizeof t.name);
    t.ndim = read_u32(&p);
    for (uint32_t d = 0; d < t.ndim && d < 4; d++)
      t.dims[d] = read_u64(&p);
    t.ggml_type = read_u32(&p);
    t.offset = read_u64(&p);
    // Strip prompt connector tensors (already in ltx-2.5-connectors.gguf).
    if (strstr(t.name, "embeddings_connector.") ||
        strstr(t.name, "caption_projection."))
      continue;
    bool is_q = (t.ggml_type == GGML_Q4_K || t.ggml_type == GGML_Q5_K ||
                 t.ggml_type == GGML_Q6_K);
    bool gate_logits = strstr(t.name, "to_gate_logits.weight") != NULL;
    if (is_q && t.ndim == 2 && (t.dims[0] % 64 == 0) && !gate_logits) {
      if (!strcmp(mode, "q4")) t.pack_bits = 4;
      else if (!strcmp(mode, "q6")) t.pack_bits = 6;
      else t.pack_bits = is_sensitive(t.name) ? 6 : 4;
    } else if (is_q && gate_logits) {
      t.pack_bits = 0;
      t.save_bf16 = true;
    } else if (t.ndim == 2 && t.dims[0] * t.dims[1] >= 1048576) {
      t.pack_bits = 0;
      t.save_bf16 = true;
    } else {
      t.pack_bits = 0;
      t.save_bf16 = false;
    }
    tensors[kept++] = t;
  }
  size_t data_off = ((size_t)(p - map) + 31u) & ~31u;
  fprintf(stderr, "Packing %zu LTX transformer tensors in mode=%s ...\n", kept,
          mode);

  int pfd = open(pay_path, O_CREAT | O_TRUNC | O_RDWR, 0600);
  if (pfd < 0) {
    perror(pay_path);
    return 1;
  }

  StEntry *entries = calloc(kept * 3, sizeof(StEntry));
  size_t n_entries = 0;
  uint64_t cursor = 0;
  int nthreads = 16;

  for (size_t i = 0; i < kept; i++) {
    const GgufTensor *t = &tensors[i];
    const uint8_t *src = map + data_off + t->offset;
    if (t->pack_bits) {
      size_t cols = (size_t)t->dims[0], rows = (size_t)t->dims[1];
      size_t qwords = (cols * (size_t)t->pack_bits) / 32;
      size_t groups = cols / 64;
      uint32_t *qout = malloc(rows * qwords * sizeof(uint32_t));
      uint16_t *sout = malloc(rows * groups * sizeof(uint16_t));
      uint16_t *bout = malloc(rows * groups * sizeof(uint16_t));
      if (!qout || !sout || !bout) abort();

      pthread_t th[16];
      WorkerArgs wa[16];
      size_t rbytes = ggml_row_bytes(t->ggml_type, cols);
      for (int w = 0; w < nthreads; w++) {
        wa[w] = (WorkerArgs){.base = src, .t = t, .qout = qout, .sout = sout,
                             .bout = bout, .rows = rows, .cols = cols,
                             .row_bytes = rbytes, .tid = w, .nthreads = nthreads};
        pthread_create(&th[w], NULL, pack_worker, &wa[w]);
      }
      for (int w = 0; w < nthreads; w++)
        pthread_join(th[w], NULL);

      // Weight U32 [rows, qwords]
      pad64(pfd, &cursor);
      StEntry *e = &entries[n_entries++];
      snprintf(e->name, sizeof e->name, "%s", t->name);
      e->dtype = "U32";
      e->ndim = 2; e->shape[0] = rows; e->shape[1] = qwords;
      e->start = cursor;
      size_t nb = rows * qwords * sizeof(uint32_t);
      write_all(pfd, qout, nb);
      cursor += nb; e->end = cursor;

      // Scales F16 [rows, groups]
      pad64(pfd, &cursor);
      e = &entries[n_entries++];
      snprintf(e->name, sizeof e->name, "%s.scales", t->name);
      e->dtype = "F16";
      e->ndim = 2; e->shape[0] = rows; e->shape[1] = groups;
      e->start = cursor;
      nb = rows * groups * sizeof(uint16_t);
      write_all(pfd, sout, nb);
      cursor += nb; e->end = cursor;

      // Biases F16 [rows, groups]
      pad64(pfd, &cursor);
      e = &entries[n_entries++];
      snprintf(e->name, sizeof e->name, "%s.biases", t->name);
      e->dtype = "F16";
      e->ndim = 2; e->shape[0] = rows; e->shape[1] = groups;
      e->start = cursor;
      write_all(pfd, bout, nb);
      cursor += nb; e->end = cursor;

      free(qout); free(sout); free(bout);
    } else if (t->save_bf16) {
      size_t cols = (size_t)t->dims[0], rows = (size_t)t->dims[1];
      uint16_t *bf = malloc(rows * cols * sizeof(uint16_t));
      if (!bf) abort();
      pthread_t th[16];
      WorkerArgs wa[16];
      size_t rbytes = ggml_row_bytes(t->ggml_type, cols);
      for (int w = 0; w < nthreads; w++) {
        wa[w] = (WorkerArgs){.base = src, .t = t, .bf16out = bf, .rows = rows,
                             .cols = cols, .row_bytes = rbytes, .tid = w,
                             .nthreads = nthreads};
        pthread_create(&th[w], NULL, pack_worker, &wa[w]);
      }
      for (int w = 0; w < nthreads; w++)
        pthread_join(th[w], NULL);
      pad64(pfd, &cursor);
      StEntry *e = &entries[n_entries++];
      snprintf(e->name, sizeof e->name, "%s", t->name);
      e->dtype = "BF16";
      e->ndim = 2; e->shape[0] = rows; e->shape[1] = cols;
      e->start = cursor;
      size_t nb = rows * cols * sizeof(uint16_t);
      write_all(pfd, bf, nb);
      cursor += nb; e->end = cursor;
      free(bf);
    } else {
      // Small F32/F16 tensor -> store as F32 in PyTorch/MLX row-major shape.
      size_t nelem = 1;
      for (uint32_t d = 0; d < t->ndim; d++) nelem *= (size_t)t->dims[d];
      float *buf = malloc(nelem * sizeof(float));
      if (!buf) abort();
      dequant_row(t->ggml_type, src, buf, nelem);
      pad64(pfd, &cursor);
      StEntry *e = &entries[n_entries++];
      snprintf(e->name, sizeof e->name, "%s", t->name);
      e->dtype = "F32";
      e->ndim = (int)t->ndim;
      for (uint32_t d = 0; d < t->ndim; d++)
        e->shape[d] = t->dims[t->ndim - 1 - d];
      e->start = cursor;
      size_t nb = nelem * sizeof(float);
      write_all(pfd, buf, nb);
      cursor += nb; e->end = cursor;
      free(buf);
    }
    if ((i + 1) % 500 == 0 || i + 1 == kept)
      fprintf(stderr, "\r  %zu/%zu tensors (%.2f GB)", i + 1, kept,
              (double)cursor / 1e9);
  }
  fputc('\n', stderr);

  // Build safetensors JSON header.
  json_t *root = json_object();
  json_t *meta = json_object();
  json_object_set_new(meta, "quench_ltx_mlx_version", json_string("1"));
  json_object_set_new(meta, "mode", json_string(mode));
  json_object_set_new(meta, "group_size", json_string("64"));
  json_object_set_new(root, "__metadata__", meta);
  for (size_t i = 0; i < n_entries; i++) {
    const StEntry *e = &entries[i];
    json_t *obj = json_object();
    json_object_set_new(obj, "dtype", json_string(e->dtype));
    json_t *sh = json_array();
    for (int d = 0; d < e->ndim; d++)
      json_array_append_new(sh, json_integer((json_int_t)e->shape[d]));
    json_object_set_new(obj, "shape", sh);
    json_t *off = json_array();
    json_array_append_new(off, json_integer((json_int_t)e->start));
    json_array_append_new(off, json_integer((json_int_t)e->end));
    json_object_set_new(obj, "data_offsets", off);
    json_object_set_new(root, e->name, obj);
  }
  char *hdr = json_dumps(root, JSON_COMPACT);
  json_decref(root);
  size_t hlen = strlen(hdr);
  // Pad JSON header with spaces so (8 + padded_hlen) is 64-byte aligned.
  size_t total_h = (8 + hlen + 63) & ~63u;
  size_t pad_spaces = total_h - 8 - hlen;
  uint64_t hdr_size = (uint64_t)(hlen + pad_spaces);

  int outfd = open(tmp_path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
  if (outfd < 0) {
    perror(tmp_path);
    return 1;
  }
  write_all(outfd, &hdr_size, 8);
  write_all(outfd, hdr, hlen);
  free(hdr);
  if (pad_spaces) {
    char sp[64];
    memset(sp, ' ', sizeof sp);
    write_all(outfd, sp, pad_spaces);
  }

  // Stream payload into final file.
  lseek(pfd, 0, SEEK_SET);
  size_t chunk_sz = 16u << 20;
  uint8_t *io = malloc(chunk_sz);
  uint64_t left = cursor;
  while (left > 0) {
    size_t want = left < chunk_sz ? (size_t)left : chunk_sz;
    ssize_t r = read(pfd, io, want);
    if (r <= 0) {
      perror("read payload");
      return 1;
    }
    write_all(outfd, io, (size_t)r);
    left -= (uint64_t)r;
  }
  free(io);
  close(pfd);
  unlink(pay_path);
  if (close(outfd) != 0 || rename(tmp_path, out_path) != 0) {
    perror("publish safetensors");
    return 1;
  }
  munmap((void *)map, fsize);
  close(infd);
  free(entries);
  free(tensors);
  fprintf(stderr, "Wrote %s (%.2f GB, %zu entries)\n", out_path,
          (double)(8 + hdr_size + cursor) / 1e9, n_entries);
  return 0;
}
