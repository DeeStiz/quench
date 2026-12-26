// Qwen EXL3: the checkpoint index joins separate experts and discovers
// the sidecar's n-gram tables. Sparse files contain just headers, codebook
// markers and the hash constants the PLE reader needs.
#include "../src/checkpoint.h"
#include "../src/engine.h"
#include "../src/exl3_banks.h"

#include <assert.h>
#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define SOURCE "model.language_model."
#define MODEL "language_model.model."
#define BANK MODEL "layers.0.mlp.switch_mlp.gate_proj."
#define NGRAM "layers.1.ple.ple_embedding.ngram_embedding."
#define FILE_NAME "model-00001-of-00001.safetensors"
#define INDEX_NAME "model.safetensors.index.json"
#define TABLE_NAME "ngram_embedding.safetensors"

static char directory[] = "/tmp/exl3-banks-XXXXXX";
enum { EXPERTS = 256, K = 2048, N = 512 };

typedef struct {
  json_t *header, *map;
  uint64_t bytes;
} shard;

// A zero dimension here means the shape ends there. The codebook marker
// has no dimensions.
static void add(shard *s, const char *name, const char *dtype, uint32_t a, uint32_t b, uint32_t c) {
  json_t *shape = json_array();
  uint64_t bytes = !strcmp(dtype, "I64") ? 8 : !strcmp(dtype, "I32") ? 4 : 2;
  uint32_t dims[] = {a, b, c};
  for (unsigned i = 0; i < 3 && dims[i]; ++i) {
    assert(!json_array_append_new(shape, json_integer(dims[i])));
    bytes *= dims[i];
  }
  json_t *t = json_pack("{s:s,s:o,s:[I,I]}", "dtype", dtype, "shape", shape, "data_offsets",
                        (json_int_t)s->bytes, (json_int_t)(s->bytes + bytes));
  assert(t && !json_object_set_new(s->header, name, t));
  if (s->map)
    assert(!json_object_set_new(s->map, name, json_string(FILE_NAME)));
  s->bytes += bytes;
}

static void write_shard(shard *s, const char *name) {
  char path[256];
  snprintf(path, sizeof path, "%s/%s", directory, name);
  FILE *out = fopen(path, "wb");
  char *header = json_dumps(s->header, JSON_COMPACT);
  assert(out && header);
  size_t used = strlen(header);
  uint64_t length = (used + 7u) & ~UINT64_C(7);
  assert(fwrite(&length, 8, 1, out) == 1 && fwrite(header, 1, used, out) == used);
  while (used++ < length)
    assert(fputc(' ', out) != EOF);
  assert(!fflush(out) && !ftruncate(fileno(out), (off_t)(8 + length + s->bytes)));
  const char *key;
  json_t *tensor;
  json_object_foreach(s->header, key, tensor) {
    uint64_t at = json_integer_value(json_array_get(json_object_get(tensor, "data_offsets"), 0));
    off_t start = (off_t)(8 + length + at);
    if (strstr(key, ".mul1")) {
      uint32_t marker = 0x83dcd12du;
      assert(pwrite(fileno(out), &marker, sizeof marker, start) == sizeof marker);
    } else if (strstr(key, ".layer_multipliers")) {
      int64_t values[] = {3, 5, 7};
      assert(pwrite(fileno(out), values, sizeof values, start) == sizeof values);
    } else if (strstr(key, ".head_offsets") || strstr(key, ".head_vocab_sizes")) {
      int64_t values[16];
      for (int i = 0; i < 16; ++i)
        values[i] = strstr(key, ".head_offsets") ? 4 * i : 4;
      assert(pwrite(fileno(out), values, sizeof values, start) == sizeof values);
    }
  }
  assert(!fclose(out));
  free(header);
  json_decref(s->header);
  if (s->map) {
    snprintf(path, sizeof path, "%s/" INDEX_NAME, directory);
    json_t *index = json_pack("{s:o}", "weight_map", s->map);
    assert(index && !json_dump_file(index, path, JSON_COMPACT));
    json_decref(index);
  }
}

enum fault { VALID, MISSING_EXPERT, BAD_WIDTH, BAD_FACTOR, FOREIGN_TABLE, BAD_ROW, SHORT_TABLE };

static uint64_t fixture(enum fault fault) {
  shard model = {.header = json_object(), .map = json_object()};
  add(&model, SOURCE "embed_tokens.signs", "F16", 8, 256, 0);
  add(&model, SOURCE "embed_tokens.trellis", "I16", 248320, 776, 0);
  uint64_t words = 0;
  // The export's file order need not be numerical. Experts in one
  // projection can have different rates, including half-bit steps.
  for (unsigned i = EXPERTS; i-- > 0;) {
    if (fault == MISSING_EXPERT && i == 37)
      continue;
    char name[160];
    uint32_t bits2 = i % 2 ? 7 : 8;
    uint32_t width = 8 * bits2 + (fault == BAD_WIDTH && i == 81);
    uint32_t inputs = fault == BAD_FACTOR && i == 143 ? K - 128 : K;
#define FIELD(key) snprintf(name, sizeof name, SOURCE "layers.0.mlp.experts.%u.gate_proj." key, i)
    FIELD("suh");
    add(&model, name, "F16", inputs, 0, 0);
    FIELD("svh");
    add(&model, name, "F16", N, 0, 0);
    FIELD("mul1");
    add(&model, name, "I32", 0, 0, 0);
    FIELD("trellis");
    add(&model, name, "I16", K / 16, N / 16, width);
#undef FIELD
    words += (K / 16) * (N / 16) * width;
  }
  write_shard(&model, FILE_NAME);
  shard tables = {.header = json_object()};
  add(&tables, SOURCE NGRAM "layer_multipliers", "I64", 3, 0, 0);
  add(&tables, SOURCE NGRAM "head_offsets", "I64", 16, 0, 0);
  add(&tables, SOURCE NGRAM "head_vocab_sizes", "I64", 16, 0, 0);
  add(&tables, SOURCE NGRAM "head_bias", "F16", 16, 128, 0);
  add(&tables, SOURCE NGRAM "shard_0.trellis", "I16", fault == SHORT_TABLE ? 63 : 1250028,
      fault == BAD_ROW ? 64 : 65, 0);
  if (fault == FOREIGN_TABLE)
    add(&tables, SOURCE "layers.1.input_layernorm.weight", "BF16", K, 0, 0);
  write_shard(&tables, TABLE_NAME);
  return words;
}

static const qd_tensor *get(const qd_checkpoint *ck, const char *name, uint32_t component) {
  const qd_tensor *match = NULL;
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    assert(!strstr(t->name, ".mlp.experts."));
    if (!strcmp(t->name, name)) {
      assert(!match && t->component == component);
      match = t;
    }
  }
  if (!match)
    fprintf(stderr, "missing %s\n", name);
  assert(match);
  return match;
}

static void check(enum fault fault) {
  uint64_t words = fixture(fault);
  char error[512] = "";
  qd_ple_tables ple;
  if (fault == BAD_ROW || fault == SHORT_TABLE) {
    assert(qd_ple_tables_read(directory, &ple, error, sizeof error) && error[0]);
    return;
  }
  qd_checkpoint *ck = qd_checkpoint_open(directory, error, sizeof error);
  if (fault != VALID) {
    assert(!ck && error[0]);
    return;
  }
  if (!ck)
    fprintf(stderr, "opening EXL3 fixture: %s\n", error);
  assert(ck && qd_checkpoint_shards(ck) == 2);
  get(ck, MODEL "embed_tokens.signs", QD_BACKBONE);
  get(ck, MODEL "embed_tokens.trellis", QD_BACKBONE);
  const qd_tensor *suh = get(ck, BANK "suh", QD_BACKBONE);
  const qd_tensor *svh = get(ck, BANK "svh", QD_BACKBONE);
  const qd_tensor *offsets = get(ck, BANK "offsets", QD_BACKBONE);
  const qd_tensor *codes = get(ck, BANK "trellis", QD_BACKBONE);
  assert(suh->dtype == QD_TYPE_F16 && suh->rank == 2 && suh->rows == EXPERTS &&
         suh->columns == K && suh->bytes == EXPERTS * K * 2u);
  assert(svh->dtype == QD_TYPE_F16 && svh->rank == 2 && svh->rows == EXPERTS &&
         svh->columns == N && svh->bytes == EXPERTS * N * 2u);
  assert(offsets->dtype == QD_TYPE_U32 && offsets->rank == 2 && offsets->rows == EXPERTS &&
         offsets->columns == 3 && offsets->bytes == EXPERTS * 3u * 4u);
  assert(codes->dtype == QD_TYPE_I16 && codes->rank == 1 && codes->rows == words &&
         codes->bytes == 2 * words);
  assert(!strcmp(qd_checkpoint_shard(ck, codes->shard), FILE_NAME));
  // Offsets are in 32-bit words, in expert-index order, independent of
  // the source order. The source positions here run backwards.
  assert(codes->stored && codes->stored->change == QD_EXL3_BANK);
  assert(offsets->stored && offsets->stored->change == QD_EXL3_BANK);
  const qd_exl3_bank *tiles = (const qd_exl3_bank *)codes->stored;
  const qd_exl3_bank *meta = (const qd_exl3_bank *)offsets->stored;
  uint32_t next = 0;
  for (unsigned e = 0; e < EXPERTS; ++e) {
    uint32_t bits2 = e % 2 ? 7 : 8;
    assert(meta->word[e] == next && meta->bits2[e] == bits2);
    assert(tiles->size[e] == K * N * bits2 / 16);
    assert(!e || tiles->file[e] < tiles->file[e - 1]);
    next += tiles->size[e] / 4;
  }
  assert(next * 4 == codes->bytes);
  const qd_tensor *bias = get(ck, MODEL NGRAM "head_bias", QD_BACKBONE);
  const qd_tensor *table = get(ck, MODEL NGRAM "shard_0.trellis", QD_PLE);
  assert(table->shard == bias->shard && !strcmp(qd_checkpoint_shard(ck, table->shard), TABLE_NAME));
  assert(qd_checkpoint_payload(ck, QD_PLE) == table->bytes);
  uint64_t start = table->offset;
  qd_checkpoint_close(ck);
  int status = qd_ple_tables_read(directory, &ple, error, sizeof error);
  if (status)
    fprintf(stderr, "reading EXL3 PLE tables: %s\n", error);
  assert(!status && ple.shards == 1 && ple.row == 130 && ple.rows[0] == 1250028);
  assert(ple.starts[0] == start && ple.strides[0] == 130 && !ple.strides[1] && !ple.strides[2]);
  assert(ple.multipliers[0] == 3 && ple.multipliers[1] == 5 && ple.multipliers[2] == 7);
  for (unsigned i = 0; i < 16; ++i)
    assert(ple.offsets[i] == 4 * i && ple.sizes[i] == 4);
  qd_ple_tables_free(&ple);
}

// Qwen3 omits the marker altogether. Qwen3.5 has one MCG scalar per
// matrix. Both must retain all the tiles when building the offset table.
static void check_text(int mcg, int wrong_marker) {
  const char *prefix = mcg ? SOURCE : "model.";
  unsigned experts = mcg ? 256 : 128, width = mcg ? 512 : 768;
  shard model = {.header = json_object(), .map = json_object()};
  char name[160], error[512] = "";
  for (unsigned i = experts; i-- > 0;) {
#define FIELD(key) snprintf(name, sizeof name, "%slayers.0.mlp.experts.%u.gate_proj.%s", prefix, i, key)
    FIELD("suh");
    add(&model, name, "F16", K, 0, 0);
    FIELD("svh");
    add(&model, name, "F16", width, 0, 0);
    if (mcg || (wrong_marker && !i)) {
      FIELD(wrong_marker && !i ? "mul1" : "mcg");
      add(&model, name, "I32", 0, 0, 0);
    }
    FIELD("trellis");
    add(&model, name, "I16", K / 16, width / 16, i ? 64 : 80);
#undef FIELD
  }
  write_shard(&model, FILE_NAME);
  qd_checkpoint *ck = qd_checkpoint_open(directory, error, sizeof error);
  if (wrong_marker) {
    assert(!ck && error[0]);
    return;
  }
  assert(ck && qd_checkpoint_count(ck) == 4);
  snprintf(name, sizeof name, "%slayers.0.mlp.switch_mlp.gate_proj.offsets", prefix);
  const qd_tensor *table = get(ck, name, QD_BACKBONE);
  assert(table->rows == experts && table->columns == 3 && table->stored);
  const qd_exl3_bank *meta = (const qd_exl3_bank *)table->stored;
  assert(meta->experts == experts && meta->book == (unsigned)mcg);
  assert(meta->word[1] == K * width * 5 / 32 && meta->bits2[1] == 8);
  assert(meta->size[1] == (mcg ? 4u : 0u));
  snprintf(name, sizeof name, "%slayers.0.mlp.switch_mlp.gate_proj.trellis", prefix);
  const qd_tensor *codes = get(ck, name, QD_BACKBONE);
  const qd_exl3_bank *tiles = (const qd_exl3_bank *)codes->stored;
  assert(tiles && tiles->size[1] == K * width / 2 && tiles->file[1] < tiles->file[0]);
  qd_checkpoint_close(ck);
}

int main(void) {
  assert(mkdtemp(directory));
  char path[256];
  snprintf(path, sizeof path, "%s/config.json", directory);
  FILE *config = fopen(path, "w");
  assert(config);
  fputs("{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"exl3\"},"
        "\"text_config\":{\"vocab_size\":248320,\"eos_token_id\":248044,\"ple_layer_ids\":[2],"
        "\"heads_per_ngram\":8,\"ngram_size\":3,\"ple_embed_dim\":2048,\"split_ngram_parts\":1}}",
        config);
  assert(!fclose(config));
  check(VALID);
  check(MISSING_EXPERT);
  check(BAD_WIDTH);
  check(BAD_FACTOR);
  check(FOREIGN_TABLE);
  check(BAD_ROW);
  check(SHORT_TABLE);
  for (int mcg = 0; mcg < 2; ++mcg) {
    check_text(mcg, 0);
    check_text(mcg, 1);
  }
  const char *files[] = {FILE_NAME, INDEX_NAME, TABLE_NAME, "config.json"};
  for (size_t i = 0; i < sizeof files / sizeof *files; ++i) {
    snprintf(path, sizeof path, "%s/%s", directory, files[i]);
    assert(!unlink(path));
  }
  assert(!rmdir(directory));
  puts("EXL3 expert banks: ok");
}
