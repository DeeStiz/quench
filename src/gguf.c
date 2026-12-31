// Clean-room pure-C23 GGUF v2/v3 header reader and validator.
#include "gguf.h"

#include <errno.h>
#include <stdarg.h>
#include <stdckdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum {
  QG_MAX_KV = 1u << 20,
  QG_MAX_TENSORS = 1u << 22,
  QG_MAX_STR = 16u << 20,
  QG_MAX_DEPTH = 4,
  QG_MAX_ALIGN = 1u << 20,
  QG_DEFAULT_ALIGN = 32
};

struct qg_file {
  char *path;
  uint32_t version;
  uint64_t alignment;
  uint64_t data_offset;
  uint64_t file_bytes;
  uint64_t kv_count;
  qg_kv *kvs;
  uint64_t tensor_count;
  qg_tensor *tensors;
  const char *arch;
  const char *name;
};

static void set_err(char *err, size_t size, const char *fmt, ...) {
  if (!err || !size)
    return;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(err, size, fmt, ap);
  va_end(ap);
}

static int read_exact(FILE *f, void *buf, size_t n) {
  return n == 0 || fread(buf, 1, n, f) == n;
}

static int read_u8(FILE *f, uint8_t *out) { return read_exact(f, out, 1); }
static int read_u16(FILE *f, uint16_t *out) {
  uint8_t b[2];
  if (!read_exact(f, b, 2))
    return 0;
  *out = (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
  return 1;
}
static int read_u32(FILE *f, uint32_t *out) {
  uint8_t b[4];
  if (!read_exact(f, b, 4))
    return 0;
  *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) |
         ((uint32_t)b[3] << 24);
  return 1;
}
static uint64_t little_u64(const uint8_t *b) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i)
    v |= (uint64_t)b[i] << (i * 8);
  return v;
}
static int read_u64(FILE *f, uint64_t *out) {
  uint8_t b[8];
  if (!read_exact(f, b, 8))
    return 0;
  *out = little_u64(b);
  return 1;
}

static char *read_str(FILE *f, uint64_t *file_left, char *err, size_t err_sz) {
  uint64_t len = 0;
  if (!read_u64(f, &len) || len > QG_MAX_STR || len > *file_left) {
    set_err(err, err_sz, "invalid or truncated GGUF string length");
    return NULL;
  }
  char *s = malloc((size_t)len + 1);
  if (!s) {
    set_err(err, err_sz, "out of memory reading GGUF string");
    return NULL;
  }
  if (!read_exact(f, s, (size_t)len)) {
    free(s);
    set_err(err, err_sz, "truncated GGUF string payload");
    return NULL;
  }
  s[len] = 0;
  *file_left -= len;
  return s;
}

static int scalar_bytes(uint32_t type, uint64_t *out) {
  switch (type) {
  case QG_META_UINT8:
  case QG_META_INT8:
  case QG_META_BOOL:
    *out = 1;
    return 1;
  case QG_META_UINT16:
  case QG_META_INT16:
    *out = 2;
    return 1;
  case QG_META_UINT32:
  case QG_META_INT32:
  case QG_META_FLOAT32:
    *out = 4;
    return 1;
  case QG_META_UINT64:
  case QG_META_INT64:
  case QG_META_FLOAT64:
    *out = 8;
    return 1;
  default:
    return 0;
  }
}

static int skip_bytes(FILE *f, uint64_t n, uint64_t *file_left) {
  if (n > *file_left)
    return 0;
  if (n > (uint64_t)INT64_MAX)
    return 0;
  if (n && fseeko(f, (off_t)n, SEEK_CUR) != 0)
    return 0;
  *file_left -= n;
  return 1;
}

// Walk a vocabulary without a stdio call and a seek for every token.
// Read at most the space the remaining length fields alone must occupy.
// Thus we never read into the next key or into tensor data.
static int skip_strings(FILE *f, uint64_t count, uint64_t *left, char *err, size_t err_sz) {
  uint8_t block[8192];
  size_t pos = 0, end = 0;
  for (; count; --count) {
    if (end - pos < 8) {
      size_t carry = end - pos;
      if (carry)
        memmove(block, block + pos, carry);
      end = count < sizeof block / 8 ? (size_t)count * 8 : sizeof block;
      if (end > *left || !read_exact(f, block + carry, end - carry)) {
        set_err(err, err_sz, "truncated GGUF string header");
        return 0;
      }
      pos = 0;
    }
    uint64_t n = little_u64(block + pos);
    pos += 8;
    *left -= 8;
    if (n <= end - pos) {
      pos += (size_t)n;
      *left -= n;
    } else {
      size_t avail = end - pos;
      *left -= avail;
      pos = end;
      if (!skip_bytes(f, n - avail, left)) {
        set_err(err, err_sz, "truncated GGUF string payload");
        return 0;
      }
    }
  }
  return 1;
}

static int skip_value(FILE *f, uint32_t type, uint64_t *file_left, int depth,
                      char *err, size_t err_sz) {
  if (depth > QG_MAX_DEPTH) {
    set_err(err, err_sz, "GGUF metadata nesting exceeds limit");
    return 0;
  }
  uint64_t sz = 0;
  if (scalar_bytes(type, &sz)) {
    if (!skip_bytes(f, sz, file_left)) {
      set_err(err, err_sz, "truncated GGUF metadata scalar");
      return 0;
    }
    return 1;
  }
  if (type == QG_META_STRING) {
    if (*file_left < 8) {
      set_err(err, err_sz, "truncated GGUF string header");
      return 0;
    }
    *file_left -= 8;
    uint64_t len = 0;
    if (!read_u64(f, &len) || len > *file_left || !skip_bytes(f, len, file_left)) {
      set_err(err, err_sz, "truncated GGUF string payload");
      return 0;
    }
    return 1;
  }
  if (type == QG_META_ARRAY) {
    if (*file_left < 12) {
      set_err(err, err_sz, "truncated GGUF array header");
      return 0;
    }
    *file_left -= 12;
    uint32_t elem_type = 0;
    uint64_t count = 0;
    if (!read_u32(f, &elem_type) || !read_u64(f, &count)) {
      set_err(err, err_sz, "truncated GGUF array header");
      return 0;
    }
    uint64_t esz = 0;
    if (scalar_bytes(elem_type, &esz)) {
      uint64_t total = 0;
      if (ckd_mul(&total, count, esz) || !skip_bytes(f, total, file_left)) {
        set_err(err, err_sz, "truncated or overflowing GGUF array payload");
        return 0;
      }
      return 1;
    }
    for (uint64_t i = 0; i < count; ++i) {
      if (!skip_value(f, elem_type, file_left, depth + 1, err, err_sz))
        return 0;
    }
    return 1;
  }
  set_err(err, err_sz, "unsupported GGUF metadata type %u", type);
  return 0;
}

static int read_kv_value(FILE *f, qg_kv *kv, uint64_t *file_left, char *err,
                         size_t err_sz) {
  uint8_t u8;
  uint16_t u16;
  uint32_t u32;
  uint64_t u64;
  float f32;
  double f64;
  switch (kv->type) {
  case QG_META_UINT8:
  case QG_META_BOOL:
    if (*file_left < 1 || !read_u8(f, &u8))
      goto eof;
    *file_left -= 1;
    kv->val.u64 = u8;
    return 1;
  case QG_META_INT8:
    if (*file_left < 1 || !read_u8(f, &u8))
      goto eof;
    *file_left -= 1;
    kv->val.i64 = (int8_t)u8;
    return 1;
  case QG_META_UINT16:
    if (*file_left < 2 || !read_u16(f, &u16))
      goto eof;
    *file_left -= 2;
    kv->val.u64 = u16;
    return 1;
  case QG_META_INT16:
    if (*file_left < 2 || !read_u16(f, &u16))
      goto eof;
    *file_left -= 2;
    kv->val.i64 = (int16_t)u16;
    return 1;
  case QG_META_UINT32:
    if (*file_left < 4 || !read_u32(f, &u32))
      goto eof;
    *file_left -= 4;
    kv->val.u64 = u32;
    return 1;
  case QG_META_INT32:
    if (*file_left < 4 || !read_u32(f, &u32))
      goto eof;
    *file_left -= 4;
    kv->val.i64 = (int32_t)u32;
    return 1;
  case QG_META_UINT64:
    if (*file_left < 8 || !read_u64(f, &u64))
      goto eof;
    *file_left -= 8;
    kv->val.u64 = u64;
    return 1;
  case QG_META_INT64:
    if (*file_left < 8 || !read_u64(f, &u64))
      goto eof;
    *file_left -= 8;
    kv->val.i64 = (int64_t)u64;
    return 1;
  case QG_META_FLOAT32:
    if (*file_left < 4 || !read_u32(f, &u32))
      goto eof;
    *file_left -= 4;
    memcpy(&f32, &u32, 4);
    kv->val.f64 = (double)f32;
    return 1;
  case QG_META_FLOAT64:
    if (*file_left < 8 || !read_u64(f, &u64))
      goto eof;
    *file_left -= 8;
    memcpy(&f64, &u64, 8);
    kv->val.f64 = f64;
    return 1;
  case QG_META_STRING:
    if (*file_left < 8)
      goto eof;
    *file_left -= 8;
    kv->val.str = read_str(f, file_left, err, err_sz);
    return kv->val.str != NULL;
  case QG_META_ARRAY: {
    if (*file_left < 12)
      goto eof;
    *file_left -= 12;
    if (!read_u32(f, &kv->array_type) || !read_u64(f, &kv->array_len))
      goto eof;
    kv->array_offset = (uint64_t)ftello(f);
    uint64_t esz = 0;
    if (scalar_bytes(kv->array_type, &esz)) {
      uint64_t total = 0;
      if (ckd_mul(&total, kv->array_len, esz) || !skip_bytes(f, total, file_left)) {
        set_err(err, err_sz, "truncated or overflowing GGUF array payload");
        return 0;
      }
      return 1;
    }
    if (kv->array_type == QG_META_STRING)
      return skip_strings(f, kv->array_len, file_left, err, err_sz);
    for (uint64_t i = 0; i < kv->array_len; ++i) {
      if (!skip_value(f, kv->array_type, file_left, 1, err, err_sz))
        return 0;
    }
    return 1;
  }
  default:
    set_err(err, err_sz, "unsupported GGUF metadata type %u", kv->type);
    return 0;
  }
eof:
  set_err(err, err_sz, "truncated GGUF metadata value");
  return 0;
}

const char *qg_type_name(uint32_t type) {
  switch (type) {
  case QG_TYPE_F32: return "F32";
  case QG_TYPE_F16: return "F16";
  case QG_TYPE_Q4_0: return "Q4_0";
  case QG_TYPE_Q4_1: return "Q4_1";
  case QG_TYPE_Q5_0: return "Q5_0";
  case QG_TYPE_Q5_1: return "Q5_1";
  case QG_TYPE_Q8_0: return "Q8_0";
  case QG_TYPE_Q8_1: return "Q8_1";
  case QG_TYPE_Q2_K: return "Q2_K";
  case QG_TYPE_Q3_K: return "Q3_K";
  case QG_TYPE_Q4_K: return "Q4_K";
  case QG_TYPE_Q5_K: return "Q5_K";
  case QG_TYPE_Q6_K: return "Q6_K";
  case QG_TYPE_Q8_K: return "Q8_K";
  case QG_TYPE_IQ2_XXS: return "IQ2_XXS";
  case QG_TYPE_IQ2_XS: return "IQ2_XS";
  case QG_TYPE_IQ3_XXS: return "IQ3_XXS";
  case QG_TYPE_IQ1_S: return "IQ1_S";
  case QG_TYPE_IQ4_NL: return "IQ4_NL";
  case QG_TYPE_IQ3_S: return "IQ3_S";
  case QG_TYPE_IQ2_S: return "IQ2_S";
  case QG_TYPE_IQ4_XS: return "IQ4_XS";
  case QG_TYPE_I8: return "I8";
  case QG_TYPE_I16: return "I16";
  case QG_TYPE_I32: return "I32";
  case QG_TYPE_I64: return "I64";
  case QG_TYPE_F64: return "F64";
  case QG_TYPE_IQ1_M: return "IQ1_M";
  case QG_TYPE_BF16: return "BF16";
  case QG_TYPE_TQ1_0: return "TQ1_0";
  case QG_TYPE_TQ2_0: return "TQ2_0";
  case QG_TYPE_MXFP4: return "MXFP4";
  case QG_TYPE_NVFP4: return "NVFP4";
  case QG_TYPE_Q2_0: return "Q2_0";
  default: return "UNKNOWN";
  }
}

int qg_type_geometry(uint32_t type, uint64_t *block_elems, uint64_t *type_bytes) {
  uint64_t b = 0, s = 0;
  switch (type) {
  case QG_TYPE_I8: b = 1; s = 1; break;
  case QG_TYPE_F16:
  case QG_TYPE_BF16:
  case QG_TYPE_I16: b = 1; s = 2; break;
  case QG_TYPE_F32:
  case QG_TYPE_I32: b = 1; s = 4; break;
  case QG_TYPE_F64:
  case QG_TYPE_I64: b = 1; s = 8; break;
  case QG_TYPE_Q4_0:
  case QG_TYPE_IQ4_NL: b = 32; s = 18; break;
  case QG_TYPE_Q4_1: b = 32; s = 20; break;
  case QG_TYPE_Q5_0: b = 32; s = 22; break;
  case QG_TYPE_Q5_1: b = 32; s = 24; break;
  case QG_TYPE_Q8_0: b = 32; s = 34; break;
  case QG_TYPE_Q8_1: b = 32; s = 36; break;
  case QG_TYPE_MXFP4: b = 32; s = 17; break;
  case QG_TYPE_NVFP4: b = 64; s = 36; break;
  case QG_TYPE_Q2_0: b = 64; s = 18; break;
  case QG_TYPE_Q2_K: b = 256; s = 84; break;
  case QG_TYPE_Q3_K: b = 256; s = 110; break;
  case QG_TYPE_Q4_K: b = 256; s = 144; break;
  case QG_TYPE_Q5_K: b = 256; s = 176; break;
  case QG_TYPE_Q6_K: b = 256; s = 210; break;
  case QG_TYPE_Q8_K: b = 256; s = 292; break;
  case QG_TYPE_IQ2_XXS: b = 256; s = 66; break;
  case QG_TYPE_IQ2_XS: b = 256; s = 74; break;
  case QG_TYPE_IQ3_XXS: b = 256; s = 98; break;
  case QG_TYPE_IQ1_S: b = 256; s = 50; break;
  case QG_TYPE_IQ3_S: b = 256; s = 110; break;
  case QG_TYPE_IQ2_S: b = 256; s = 82; break;
  case QG_TYPE_IQ4_XS: b = 256; s = 136; break;
  case QG_TYPE_IQ1_M: b = 256; s = 56; break;
  case QG_TYPE_TQ1_0: b = 256; s = 54; break;
  case QG_TYPE_TQ2_0: b = 256; s = 66; break;
  default: return -1;
  }
  if (block_elems)
    *block_elems = b;
  if (type_bytes)
    *type_bytes = s;
  return 0;
}

int qg_tensor_bytes(uint32_t type, uint32_t dims, const uint64_t *shape,
                    uint64_t *out_elements, uint64_t *out_bytes) {
  if (!dims || dims > 4 || !shape)
    return -1;
  uint64_t blck = 0, tsz = 0;
  if (qg_type_geometry(type, &blck, &tsz))
    return -1;
  if (shape[0] % blck != 0)
    return -1;
  uint64_t elems = 1;
  for (uint32_t i = 0; i < dims; ++i) {
    if (!shape[i] || ckd_mul(&elems, elems, shape[i]))
      return -1;
  }
  uint64_t blocks = elems / blck, bytes = 0;
  if (ckd_mul(&bytes, blocks, tsz))
    return -1;
  if (out_elements)
    *out_elements = elems;
  if (out_bytes)
    *out_bytes = bytes;
  return 0;
}

int qg_is_gguf(const char *path) {
  struct stat st;
  if (!path || stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 4)
    return 0;
  FILE *f = fopen(path, "rb");
  if (!f)
    return 0;
  char magic[4];
  int ok = fread(magic, 1, 4, f) == 4 && !memcmp(magic, "GGUF", 4);
  fclose(f);
  return ok;
}

typedef struct {
  uint64_t start, end;
} qg_span;

static int cmp_span(const void *a, const void *b) {
  const qg_span *x = a, *y = b;
  if (x->start != y->start)
    return x->start < y->start ? -1 : 1;
  return x->end < y->end ? -1 : (x->end > y->end ? 1 : 0);
}

void qg_close(qg_file *g) {
  if (!g)
    return;
  if (g->kvs) {
    for (uint64_t i = 0; i < g->kv_count; ++i) {
      free(g->kvs[i].key);
      if (g->kvs[i].type == QG_META_STRING)
        free(g->kvs[i].val.str);
    }
    free(g->kvs);
  }
  if (g->tensors) {
    for (uint64_t i = 0; i < g->tensor_count; ++i)
      free(g->tensors[i].name);
    free(g->tensors);
  }
  free(g->path);
  free(g);
}

qg_file *qg_open(const char *path, char *error, size_t error_size) {
  struct stat st;
  if (!path || stat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
    set_err(error, error_size, "cannot stat GGUF file %s: %s",
            path ? path : "(null)", strerror(errno));
    return NULL;
  }
  if (st.st_size < 24) {
    set_err(error, error_size, "%s: too small for GGUF header", path);
    return NULL;
  }
  FILE *f = fopen(path, "rb");
  if (!f) {
    set_err(error, error_size, "cannot open %s: %s", path, strerror(errno));
    return NULL;
  }
  qg_file *g = calloc(1, sizeof *g);
  qg_span *spans = NULL;
  if (!g) {
    set_err(error, error_size, "out of memory");
    fclose(f);
    return NULL;
  }
  if (!(g->path = strdup(path))) {
    set_err(error, error_size, "out of memory");
    goto fail;
  }
  g->file_bytes = (uint64_t)st.st_size;
  g->alignment = QG_DEFAULT_ALIGN;
  uint64_t left = g->file_bytes;
  char magic[4];
  if (!read_exact(f, magic, 4) || memcmp(magic, "GGUF", 4)) {
    set_err(error, error_size, "%s: invalid GGUF magic", path);
    goto fail;
  }
  if (!read_u32(f, &g->version) || (g->version != 2 && g->version != 3)) {
    set_err(error, error_size, "%s: unsupported GGUF version %u", path,
            g->version);
    goto fail;
  }
  uint64_t tc = 0, kc = 0;
  if (!read_u64(f, &tc) || !read_u64(f, &kc)) {
    set_err(error, error_size, "%s: truncated GGUF header", path);
    goto fail;
  }
  left -= 24;
  if (kc > QG_MAX_KV || tc > QG_MAX_TENSORS) {
    set_err(error, error_size, "%s: GGUF directory count exceeds limit", path);
    goto fail;
  }
  g->kvs = kc ? calloc((size_t)kc, sizeof *g->kvs) : NULL;
  if (kc && !g->kvs) {
    set_err(error, error_size, "out of memory allocating GGUF metadata");
    goto fail;
  }
  for (uint64_t i = 0; i < kc; ++i) {
    qg_kv *kv = &g->kvs[i];
    if (left < 8) {
      set_err(error, error_size, "%s: truncated GGUF key header", path);
      goto fail;
    }
    left -= 8;
    kv->key = read_str(f, &left, error, error_size);
    if (!kv->key)
      goto fail;
    if (left < 4 || !read_u32(f, &kv->type)) {
      free(kv->key);
      kv->key = NULL;
      set_err(error, error_size, "%s: truncated GGUF value type", path);
      goto fail;
    }
    left -= 4;
    if (!read_kv_value(f, kv, &left, error, error_size)) {
      g->kv_count = i + 1;
      goto fail;
    }
    g->kv_count = i + 1;
    if (!strcmp(kv->key, "general.architecture") && kv->type == QG_META_STRING)
      g->arch = kv->val.str;
    else if (!strcmp(kv->key, "general.name") && kv->type == QG_META_STRING)
      g->name = kv->val.str;
    else if (!strcmp(kv->key, "general.alignment")) {
      uint64_t al = 0;
      if (kv->type == QG_META_UINT32 || kv->type == QG_META_UINT64)
        al = kv->val.u64;
      else if ((kv->type == QG_META_INT32 || kv->type == QG_META_INT64) &&
               kv->val.i64 > 0)
        al = (uint64_t)kv->val.i64;
      if (!al || al > QG_MAX_ALIGN || (al & (al - 1)) != 0) {
        set_err(error, error_size, "%s: invalid general.alignment", path);
        goto fail;
      }
      g->alignment = al;
    }
  }
  g->tensors = tc ? calloc((size_t)tc, sizeof *g->tensors) : NULL;
  if (tc && !g->tensors) {
    set_err(error, error_size, "out of memory allocating GGUF tensors");
    goto fail;
  }
  spans = tc ? malloc((size_t)tc * sizeof *spans) : NULL;
  if (tc && !spans) {
    set_err(error, error_size, "out of memory allocating GGUF spans");
    goto fail;
  }
  for (uint64_t i = 0; i < tc; ++i) {
    qg_tensor *t = &g->tensors[i];
    if (left < 8) {
      set_err(error, error_size, "%s: truncated GGUF tensor name header", path);
      goto fail;
    }
    left -= 8;
    t->name = read_str(f, &left, error, error_size);
    if (!t->name)
      goto fail;
    g->tensor_count = i + 1;
    if (left < 4 || !read_u32(f, &t->dims) || !t->dims || t->dims > 4) {
      set_err(error, error_size, "%s: invalid dims for tensor %s", path, t->name);
      goto fail;
    }
    left -= 4;
    for (uint32_t d = 0; d < t->dims; ++d) {
      if (left < 8 || !read_u64(f, &t->shape[d])) {
        set_err(error, error_size, "%s: truncated shape for tensor %s", path,
                t->name);
        goto fail;
      }
      left -= 8;
    }
    // llama-quantize writes four dimensions, the unused ones as 1.
    while (t->dims > 1 && t->shape[t->dims - 1] == 1)
      --t->dims;
    if (left < 12 || !read_u32(f, &t->type) || !read_u64(f, &t->offset)) {
      set_err(error, error_size, "%s: truncated descriptor for tensor %s", path,
              t->name);
      goto fail;
    }
    left -= 12;
    if (qg_tensor_bytes(t->type, t->dims, t->shape, &t->elements, &t->bytes)) {
      set_err(error, error_size, "%s: unsupported type %u or bad shape for %s",
              path, t->type, t->name);
      goto fail;
    }
    if (t->offset % g->alignment != 0) {
      set_err(error, error_size, "%s: unaligned offset for tensor %s", path,
              t->name);
      goto fail;
    }
    uint64_t end = 0;
    if (ckd_add(&end, t->offset, t->bytes)) {
      set_err(error, error_size, "%s: offset overflow for tensor %s", path,
              t->name);
      goto fail;
    }
    spans[i] = (qg_span){t->offset, end};
  }
  uint64_t header_end = g->file_bytes - left;
  uint64_t rem = header_end % g->alignment;
  uint64_t pad = rem ? (g->alignment - rem) : 0;
  if (ckd_add(&g->data_offset, header_end, pad) || g->data_offset > g->file_bytes) {
    set_err(error, error_size, "%s: GGUF data section past EOF", path);
    goto fail;
  }
  uint64_t payload_avail = g->file_bytes - g->data_offset;
  if (tc > 1)
    qsort(spans, (size_t)tc, sizeof *spans, cmp_span);
  for (uint64_t i = 0; i < tc; ++i) {
    if (spans[i].end > payload_avail) {
      set_err(error, error_size, "%s: tensor payload extends past EOF", path);
      goto fail;
    }
    if (i > 0 && spans[i].start < spans[i - 1].end) {
      set_err(error, error_size, "%s: overlapping tensor payloads", path);
      goto fail;
    }
  }
  free(spans);
  fclose(f);
  return g;
fail:
  free(spans);
  fclose(f);
  qg_close(g);
  return NULL;
}

uint32_t qg_version(const qg_file *g) { return g->version; }
uint64_t qg_alignment(const qg_file *g) { return g->alignment; }
uint64_t qg_data_offset(const qg_file *g) { return g->data_offset; }
uint64_t qg_file_bytes(const qg_file *g) { return g->file_bytes; }
const char *qg_path(const qg_file *g) { return g->path; }
const char *qg_architecture(const qg_file *g) { return g->arch; }
const char *qg_name(const qg_file *g) { return g->name; }
uint64_t qg_kv_count(const qg_file *g) { return g->kv_count; }
const qg_kv *qg_kv_at(const qg_file *g, uint64_t i) {
  return i < g->kv_count ? &g->kvs[i] : NULL;
}
const qg_kv *qg_find_kv(const qg_file *g, const char *key) {
  if (!g || !key)
    return NULL;
  for (uint64_t i = 0; i < g->kv_count; ++i)
    if (!strcmp(g->kvs[i].key, key))
      return &g->kvs[i];
  return NULL;
}
int qg_each(const qg_file *g, const qg_kv *kv,
            int (*item)(void *context, uint64_t index, const qg_kv *value), void *context) {
  if (!kv || kv->type != QG_META_ARRAY)
    return -1;
  FILE *f = fopen(g->path, "rb");
  if (!f)
    return -1;
  uint64_t left = g->file_bytes - kv->array_offset;
  int status = fseeko(f, (off_t)kv->array_offset, SEEK_SET) ? -1 : 0;
  for (uint64_t i = 0; !status && i < kv->array_len; ++i) {
    qg_kv value = {.type = kv->array_type};
    if (!read_kv_value(f, &value, &left, NULL, 0))
      status = -1;
    else
      status = item(context, i, &value);
    if (value.type == QG_META_STRING)
      free(value.val.str);
  }
  fclose(f);
  return status;
}
uint64_t qg_tensor_count(const qg_file *g) { return g->tensor_count; }
const qg_tensor *qg_tensor_at(const qg_file *g, uint64_t i) {
  return i < g->tensor_count ? &g->tensors[i] : NULL;
}
