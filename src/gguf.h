// Clean-room pure-C23 GGUF v2/v3 header reader and tensor inspector.
// Reads metadata and tensor descriptors with checked arithmetic; never maps or
// allocates tensor payloads.
#ifndef QUENCH_GGUF_H
#define QUENCH_GGUF_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
  QG_TYPE_F32 = 0,
  QG_TYPE_F16 = 1,
  QG_TYPE_Q4_0 = 2,
  QG_TYPE_Q4_1 = 3,
  QG_TYPE_Q5_0 = 6,
  QG_TYPE_Q5_1 = 7,
  QG_TYPE_Q8_0 = 8,
  QG_TYPE_Q8_1 = 9,
  QG_TYPE_Q2_K = 10,
  QG_TYPE_Q3_K = 11,
  QG_TYPE_Q4_K = 12,
  QG_TYPE_Q5_K = 13,
  QG_TYPE_Q6_K = 14,
  QG_TYPE_Q8_K = 15,
  QG_TYPE_IQ2_XXS = 16,
  QG_TYPE_IQ2_XS = 17,
  QG_TYPE_IQ3_XXS = 18,
  QG_TYPE_IQ1_S = 19,
  QG_TYPE_IQ4_NL = 20,
  QG_TYPE_IQ3_S = 21,
  QG_TYPE_IQ2_S = 22,
  QG_TYPE_IQ4_XS = 23,
  QG_TYPE_I8 = 24,
  QG_TYPE_I16 = 25,
  QG_TYPE_I32 = 26,
  QG_TYPE_I64 = 27,
  QG_TYPE_F64 = 28,
  QG_TYPE_IQ1_M = 29,
  QG_TYPE_BF16 = 30,
  QG_TYPE_TQ1_0 = 34,
  QG_TYPE_TQ2_0 = 35,
  QG_TYPE_MXFP4 = 39,
  QG_TYPE_NVFP4 = 40,
  QG_TYPE_Q2_0 = 42
} qg_type;

typedef enum {
  QG_META_UINT8 = 0,
  QG_META_INT8 = 1,
  QG_META_UINT16 = 2,
  QG_META_INT16 = 3,
  QG_META_UINT32 = 4,
  QG_META_INT32 = 5,
  QG_META_FLOAT32 = 6,
  QG_META_BOOL = 7,
  QG_META_STRING = 8,
  QG_META_ARRAY = 9,
  QG_META_UINT64 = 10,
  QG_META_INT64 = 11,
  QG_META_FLOAT64 = 12
} qg_meta_type;

typedef struct {
  char *key;
  uint32_t type;
  uint32_t array_type;
  uint64_t array_len;
  uint64_t array_offset; // of an array's first element in the file (qg_each)
  union {
    uint64_t u64;
    int64_t i64;
    double f64;
    char *str;
  } val;
} qg_kv;

typedef struct {
  char *name;
  uint32_t dims;
  uint64_t shape[4];
  uint32_t type;
  uint64_t offset;   // relative to qg_data_offset(g)
  uint64_t bytes;
  uint64_t elements;
} qg_tensor;

typedef struct qg_file qg_file;

// 1 if path is a regular file beginning with the 4-byte "GGUF" magic.
int qg_is_gguf(const char *path);

// Open and validate a GGUF v2/v3 file header and tensor directory.
qg_file *qg_open(const char *path, char *error, size_t error_size);
void qg_close(qg_file *g);

uint32_t qg_version(const qg_file *g);
uint64_t qg_alignment(const qg_file *g);
uint64_t qg_data_offset(const qg_file *g);
uint64_t qg_file_bytes(const qg_file *g);
const char *qg_path(const qg_file *g); // as given to qg_open
const char *qg_architecture(const qg_file *g);
const char *qg_name(const qg_file *g);

uint64_t qg_kv_count(const qg_file *g);
const qg_kv *qg_kv_at(const qg_file *g, uint64_t index);
const qg_kv *qg_find_kv(const qg_file *g, const char *key);
// Reads an array's elements from the file, in order, each as a value without a
// key that lasts for the call. Stops at the first item() that isn't 0 and
// returns it; -1 when kv is no array or can't be read.
int qg_each(const qg_file *g, const qg_kv *kv,
            int (*item)(void *context, uint64_t index, const qg_kv *value), void *context);

uint64_t qg_tensor_count(const qg_file *g);
const qg_tensor *qg_tensor_at(const qg_file *g, uint64_t index);

// GGML tensor type metadata and exact checked payload byte calculation.
const char *qg_type_name(uint32_t type);
int qg_type_geometry(uint32_t type, uint64_t *block_elems, uint64_t *type_bytes);
int qg_tensor_bytes(uint32_t type, uint32_t dims, const uint64_t *shape,
                    uint64_t *out_elements, uint64_t *out_bytes);

#endif
