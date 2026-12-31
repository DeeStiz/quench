// Pure-C23 unit tests for src/gguf.c (no model, no GPU).
#include "../src/gguf.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void put_u8(FILE *f, uint8_t v) { assert(fwrite(&v, 1, 1, f) == 1); }
static void put_u32(FILE *f, uint32_t v) {
  uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16),
                  (uint8_t)(v >> 24)};
  assert(fwrite(b, 1, 4, f) == 4);
}
static void put_u64(FILE *f, uint64_t v) {
  uint8_t b[8];
  for (int i = 0; i < 8; ++i)
    b[i] = (uint8_t)(v >> (i * 8));
  assert(fwrite(b, 1, 8, f) == 8);
}
static void put_str(FILE *f, const char *s) {
  size_t n = strlen(s);
  put_u64(f, (uint64_t)n);
  if (n)
    assert(fwrite(s, 1, n, f) == n);
}

static void write_valid(const char *path, uint32_t version, uint32_t align,
                        int truncate, int overlap) {
  FILE *f = fopen(path, "wb");
  assert(f);
  assert(fwrite("GGUF", 1, 4, f) == 4);
  put_u32(f, version);
  put_u64(f, 2); // 2 tensors
  put_u64(f, 4); // 4 kvs
  put_str(f, "general.architecture");
  put_u32(f, QG_META_STRING);
  put_str(f, "qwen4_moe");
  put_str(f, "general.name");
  put_u32(f, QG_META_STRING);
  put_str(f, "TestModel");
  put_str(f, "general.alignment");
  put_u32(f, QG_META_UINT32);
  put_u32(f, align);
  put_str(f, "tokenizer.ggml.tokens");
  put_u32(f, QG_META_ARRAY);
  put_u32(f, QG_META_STRING);
  // A run of empty strings ends five bytes before the next 8 KiB
  // boundary. The following length straddles it. Its payload spans two
  // more blocks and the next array element still has to be readable.
  put_u64(f, 1026);
  put_str(f, "abc");
  for (size_t i = 0; i < 1022; ++i)
    put_str(f, "");
  put_u64(f, 16385);
  for (size_t i = 0; i < 16385; ++i)
    put_u8(f, 'b');
  put_str(f, "hi");
  put_str(f, "");
  // Tensor 0: Q4_K [256, 2] -> 2 * 144 = 288 bytes
  put_str(f, "blk.0.ffn_gate.weight");
  put_u32(f, 2);
  put_u64(f, 256);
  put_u64(f, 2);
  put_u32(f, QG_TYPE_Q4_K);
  put_u64(f, 0);
  // Tensor 1: BF16 [32] -> 64 bytes
  put_str(f, "blk.0.norm.weight");
  put_u32(f, 1);
  put_u64(f, 32);
  put_u32(f, QG_TYPE_BF16);
  uint64_t off1 = overlap ? 64 : ((288 + align - 1) / align) * align;
  put_u64(f, off1);
  long pos = ftell(f);
  assert(pos > 0);
  long pad = (long)(((uint64_t)pos + align - 1) / align * align) - pos;
  for (long i = 0; i < pad; ++i)
    put_u8(f, 0);
  uint64_t total_payload = (overlap ? 64 : off1) + 64;
  if (truncate)
    total_payload -= 1;
  for (uint64_t i = 0; i < total_payload; ++i)
    put_u8(f, 0xaa);
  fclose(f);
}

int main(void) {
  uint64_t elems = 0, bytes = 0;
  uint64_t s1[] = {256, 4};
  assert(!qg_tensor_bytes(QG_TYPE_Q4_K, 2, s1, &elems, &bytes) &&
         elems == 1024 && bytes == 576);
  assert(!qg_tensor_bytes(QG_TYPE_TQ2_0, 2, s1, &elems, &bytes) &&
         elems == 1024 && bytes == 264);
  uint64_t s2[] = {32, 3};
  assert(!qg_tensor_bytes(QG_TYPE_MXFP4, 2, s2, &elems, &bytes) &&
         elems == 96 && bytes == 51);
  assert(!qg_tensor_bytes(QG_TYPE_Q8_0, 2, s2, &elems, &bytes) &&
         elems == 96 && bytes == 102);
  uint64_t s3[] = {64, 5};
  assert(!qg_tensor_bytes(QG_TYPE_NVFP4, 2, s3, &elems, &bytes) &&
         elems == 320 && bytes == 180);
  assert(!strcmp(qg_type_name(QG_TYPE_NVFP4), "NVFP4"));
  uint64_t bad_shape[] = {17, 2};
  assert(qg_tensor_bytes(QG_TYPE_Q4_K, 2, bad_shape, &elems, &bytes) == -1);
  uint64_t ovf_shape[] = {256, UINT64_MAX};
  assert(qg_tensor_bytes(QG_TYPE_Q4_K, 2, ovf_shape, &elems, &bytes) == -1);
  assert(!strcmp(qg_type_name(QG_TYPE_BF16), "BF16"));
  assert(!strcmp(qg_type_name(9999), "UNKNOWN"));

  char tmpl[] = "/tmp/quench_gguf_test_XXXXXX";
  int fd = mkstemp(tmpl);
  assert(fd >= 0);
  close(fd);
  char err[256];

  write_valid(tmpl, 3, 64, 0, 0);
  assert(qg_is_gguf(tmpl));
  qg_file *g = qg_open(tmpl, err, sizeof err);
  assert(g);
  assert(qg_version(g) == 3);
  assert(qg_alignment(g) == 64);
  assert(qg_data_offset(g) % 64 == 0);
  assert(!strcmp(qg_architecture(g), "qwen4_moe"));
  assert(!strcmp(qg_name(g), "TestModel"));
  assert(qg_kv_count(g) == 4);
  const qg_kv *toks = qg_find_kv(g, "tokenizer.ggml.tokens");
  assert(toks && toks->type == QG_META_ARRAY && toks->array_len == 1026);
  uint64_t offset = toks->array_offset;
  assert(qg_tensor_count(g) == 2);
  assert(qg_tensor_at(g, 0)->bytes == 288);
  assert(qg_tensor_at(g, 1)->bytes == 64);
  qg_close(g);

  // Invalid length at the crossing, then a short final header.
  FILE *file = fopen(tmpl, "r+b");
  assert(file && !fseek(file, (long)offset + 8187, SEEK_SET));
  put_u64(file, UINT64_MAX);
  assert(!fclose(file));
  assert(!qg_open(tmpl, err, sizeof err) && strstr(err, "string payload"));
  write_valid(tmpl, 3, 64, 0, 0);
  assert(!truncate(tmpl, (off_t)(offset + 8187 + 8 + 16385 + 10 + 7)));
  assert(!qg_open(tmpl, err, sizeof err) && strstr(err, "string header"));

  // Version 2 valid
  write_valid(tmpl, 2, 32, 0, 0);
  g = qg_open(tmpl, err, sizeof err);
  assert(g && qg_version(g) == 2);
  qg_close(g);

  // Reject bad version, bad alignment, truncation, overlap
  write_valid(tmpl, 4, 32, 0, 0);
  assert(!qg_open(tmpl, err, sizeof err));
  write_valid(tmpl, 3, 48, 0, 0);
  assert(!qg_open(tmpl, err, sizeof err));
  write_valid(tmpl, 3, 64, 1, 0);
  assert(!qg_open(tmpl, err, sizeof err));
  write_valid(tmpl, 3, 64, 0, 1);
  assert(!qg_open(tmpl, err, sizeof err));

  unlink(tmpl);
  puts("gguf_test: ok");
  return 0;
}
