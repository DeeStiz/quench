// Portable test of src/moe_experts.c over synthetic safetensors checkpoints:
// verifies 9-part MLX affine, 9-part MXFP4, 512 experts, top-22, step and
// chunk slot remapping, and round-trip SSD reads without Metal.
#include "../src/checkpoint.h"
#include "../src/moe_experts.h"

#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    if (!(x)) {                                                                                    \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);                                      \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

typedef struct {
  void *data[64];
  uint32_t buffers;
} mem_host;

static int make_buffer(void *context, uint64_t bytes, uint32_t *handle, void **data) {
  mem_host *h = context;
  CHECK(h->buffers < 64);
  *data = h->data[h->buffers] = calloc(1, bytes);
  *handle = h->buffers++;
  return *data ? 0 : -1;
}

static void free_host(mem_host *h) {
  for (uint32_t i = 0; i < h->buffers; ++i)
    free(h->data[i]);
  memset(h, 0, sizeof *h);
}

static uint8_t tag_byte(uint32_t layer, uint32_t expert, uint32_t part, uint64_t i) {
  return (uint8_t)(layer * 37u + expert * 11u + part * 5u + i * 3u + 1u);
}

static void write_safetensors_dir(const char *dir, const char *prefix, const char *bank,
                                  qd_moe_kind kind, uint32_t layers, uint32_t experts) {
  static const char *const mat3[] = {"gate_proj", "up_proj", "down_proj"};
  static const char *const mlx_f[] = {"weight", "scales", "biases"};
  static const char *const mxfp4_f[] = {"weight", "scales", "bias"};
  const char *const *fields = kind == QD_MOE_MXFP4_3 ? mxfp4_f : mlx_f;
  const char *dtypes[3] = {
      "U32", kind == QD_MOE_MXFP4_3 ? "U8" : "BF16", "BF16",
  };
  const uint64_t per_e[3] = {256, 64, kind == QD_MOE_MXFP4_3 ? 32 : 64};

  json_t *hdr = json_object();
  uint64_t off = 0;
  for (uint32_t l = 0; l < layers; ++l) {
    for (uint32_t p = 0; p < 9; ++p) {
      char name[160];
      snprintf(name, sizeof name, "%s%u.%s.%s.%s", prefix, l, bank, mat3[p / 3], fields[p % 3]);
      uint64_t len = (uint64_t)experts * per_e[p % 3];
      json_t *entry = json_object();
      json_object_set_new(entry, "dtype", json_string(dtypes[p % 3]));
      json_t *shape = json_array();
      json_array_append_new(shape, json_integer((json_int_t)experts));
      json_array_append_new(shape, json_integer(16));
      if (p % 3 == 0)
        json_array_append_new(shape, json_integer(4));
      else if (kind == QD_MOE_MLX_3 || p % 3 == 1)
        json_array_append_new(shape, json_integer((json_int_t)(per_e[p % 3] / (p % 3 == 1 && kind == QD_MOE_MXFP4_3 ? 16 : 32))));
      json_object_set_new(entry, "shape", shape);
      json_t *offs = json_array();
      json_array_append_new(offs, json_integer((json_int_t)off));
      json_array_append_new(offs, json_integer((json_int_t)(off + len)));
      json_object_set_new(entry, "data_offsets", offs);
      json_object_set_new(hdr, name, entry);
      off += len;
    }
  }
  char *text = json_dumps(hdr, JSON_COMPACT);
  CHECK(text != NULL);
  uint64_t hlen = strlen(text);
  char path[512];
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  FILE *f = fopen(path, "wb");
  CHECK(f != NULL);
  CHECK(fwrite(&hlen, 8, 1, f) == 1);
  CHECK(fwrite(text, 1, hlen, f) == hlen);
  for (uint32_t l = 0; l < layers; ++l) {
    for (uint32_t p = 0; p < 9; ++p) {
      uint64_t pe = per_e[p % 3];
      for (uint32_t e = 0; e < experts; ++e) {
        uint8_t buf[256];
        for (uint64_t i = 0; i < pe; ++i)
          buf[i] = tag_byte(l, e, p, i);
        CHECK(fwrite(buf, 1, pe, f) == pe);
      }
    }
  }
  CHECK(!fclose(f));
  free(text);
  json_decref(hdr);
}

static void run_case(qd_moe_kind kind, const char *prefix, const char *bank, uint32_t layers,
                     uint32_t experts) {
  char dir[] = "/tmp/quench-moe-experts-XXXXXX";
  CHECK(mkdtemp(dir) != NULL);
  write_safetensors_dir(dir, prefix, bank, kind, layers, experts);

  char err[256] = {0};
  qd_checkpoint *ck = qd_checkpoint_open(dir, err, sizeof err);
  if (!ck)
    fprintf(stderr, "checkpoint_open: %s\n", err);
  CHECK(ck != NULL);

  qd_moe_spec spec = {.kind = kind, .layers = layers, .experts = experts,
                      .prefix = prefix, .bank = bank};
  qd_moe_map map;
  CHECK(!qd_moe_map_open(ck, &spec, &map, err, sizeof err));
  CHECK(map.files.parts == 9);
  CHECK(map.files.layers == layers);
  CHECK(map.files.experts == experts);

  uint64_t least = qd_expert_store_least(&map.files);
  uint64_t all = qd_expert_store_all(&map.files);
  CHECK(least > 0 && all == least * layers);

  mem_host h = {0};
  qd_expert_host host = {.context = &h, .buffer = make_buffer};
  // Budget smaller than all experts so eviction is exercised.
  uint64_t budget = least + least / 2;
  qd_expert_store *store = qd_expert_store_open(&map.files, budget, &host, err, sizeof err);
  CHECK(store != NULL);

  for (uint32_t l = 0; l < layers; ++l) {
    qd_expert_layer x = {0};
    qd_moe_bind_layer(store, &map, l, &x);
    CHECK(x.gate.weight == qd_expert_store_buffer(store, l, 0));
    CHECK(x.down.biases == qd_expert_store_buffer(store, l, 8));

    // Step load with 10 experts (including highest IDs up to experts-1).
    uint32_t want[10] = {0, 1, 7, 15, 63, experts / 2 - 1, experts / 2,
                         experts - 3, experts - 2, experts - 1};
    uint32_t ids[10];
    memcpy(ids, want, sizeof want);
    if (qd_moe_load_step(store, &map, l, ids, 10, err, sizeof err)) {
      fprintf(stderr, "load_step: %s\n", err);
      exit(1);
    }
    for (uint32_t i = 0; i < 10; ++i) {
      for (uint32_t p = 0; p < 9; ++p) {
        uint32_t buf_h = qd_expert_store_buffer(store, l, p);
        uint64_t stride = map.files.bytes[0][p];
        const uint8_t *got = (const uint8_t *)h.data[buf_h] + (uint64_t)ids[i] * stride;
        for (uint64_t b = 0; b < stride; ++b)
          CHECK(got[b] == tag_byte(l, want[i], p, b));
      }
    }

    // Chunk load: 3 runs covering 2, 1, and 3 tiles (with trim8 bits in upper nibble).
    uint32_t owner[6] = {experts - 1, experts - 1, 42, 5, 5, 5};
    uint32_t runs[4] = {3, (0u | (2u << 24) | (1u << 28)), (2u | (1u << 24) | (3u << 28)),
                        (3u | (3u << 24))};
    uint32_t orig[3] = {experts - 1, 42, 5};
    CHECK(!qd_moe_load_chunk(store, &map, l, owner, runs, 8, err, sizeof err));
    CHECK(owner[0] == owner[1]);
    CHECK(owner[3] == owner[4] && owner[4] == owner[5]);
    uint32_t slots[3] = {owner[0], owner[2], owner[3]};
    for (uint32_t i = 0; i < 3; ++i) {
      for (uint32_t p = 0; p < 9; ++p) {
        uint32_t buf_h = qd_expert_store_buffer(store, l, p);
        uint64_t stride = map.files.bytes[0][p];
        const uint8_t *got = (const uint8_t *)h.data[buf_h] + (uint64_t)slots[i] * stride;
        for (uint64_t b = 0; b < stride; ++b)
          CHECK(got[b] == tag_byte(l, orig[i], p, b));
      }
    }
  }

  qd_expert_store_close(store);
  free_host(&h);
  qd_moe_map_free(&map);
  qd_checkpoint_close(ck);
  char path[512];
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  remove(path);
  rmdir(dir);
}

static void test_mlx2_heterogeneous(void) {
  // Variable per-layer expert counts and intermediate sizes (Bolt 74B).
  static const char *const mats[2] = {"fc1", "fc2"};
  static const char *const fields[3] = {"weight", "scales", "biases"};
  static const char *const dtypes[3] = {"U32", "BF16", "BF16"};
  const uint32_t layer_ids[2] = {2, 5};
  const uint32_t layer_e[2] = {16, 32};
  const uint64_t layer_pe[2][3] = {{128, 32, 32}, {256, 64, 64}};

  char dir[] = "/tmp/quench-moe-het-XXXXXX";
  CHECK(mkdtemp(dir) != NULL);
  json_t *hdr = json_object();
  uint64_t off = 0;
  for (uint32_t l = 0; l < 2; ++l) {
    for (uint32_t p = 0; p < 6; ++p) {
      char name[160];
      snprintf(name, sizeof name, "backbone.layers.%u.mixer.switch_mlp.%s.%s",
               layer_ids[l], mats[p / 3], fields[p % 3]);
      uint64_t len = (uint64_t)layer_e[l] * layer_pe[l][p % 3];
      json_t *entry = json_object();
      json_object_set_new(entry, "dtype", json_string(dtypes[p % 3]));
      json_t *shape = json_array();
      json_array_append_new(shape, json_integer((json_int_t)layer_e[l]));
      json_array_append_new(shape, json_integer((json_int_t)(layer_pe[l][p % 3] / (p % 3 ? 2 : 4))));
      json_object_set_new(entry, "shape", shape);
      json_t *offs = json_array();
      json_array_append_new(offs, json_integer((json_int_t)off));
      json_array_append_new(offs, json_integer((json_int_t)(off + len)));
      json_object_set_new(entry, "data_offsets", offs);
      json_object_set_new(hdr, name, entry);
      off += len;
    }
  }
  char *text = json_dumps(hdr, JSON_COMPACT);
  CHECK(text != NULL);
  uint64_t hlen = strlen(text);
  char path[512];
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  FILE *f = fopen(path, "wb");
  CHECK(f != NULL);
  CHECK(fwrite(&hlen, 8, 1, f) == 1 && fwrite(text, 1, hlen, f) == hlen);
  for (uint32_t l = 0; l < 2; ++l) {
    for (uint32_t p = 0; p < 6; ++p) {
      uint64_t pe = layer_pe[l][p % 3];
      for (uint32_t e = 0; e < layer_e[l]; ++e) {
        uint8_t buf[256];
        for (uint64_t i = 0; i < pe; ++i)
          buf[i] = tag_byte(l, e, p, i);
        CHECK(fwrite(buf, 1, pe, f) == pe);
      }
    }
  }
  CHECK(!fclose(f));
  free(text);
  json_decref(hdr);

  char err[256] = {0};
  qd_checkpoint *ck = qd_checkpoint_open(dir, err, sizeof err);
  CHECK(ck != NULL);
  const uint32_t layer_i[2] = {128, 256};
  // Reject heterogeneous sizes when the caller does not supply padded widths
  // (3-matrix SwiGLU consumers cannot address padded slots safely).
  qd_moe_spec no_pad = {.kind = QD_MOE_MLX_2,
                        .layers = 2,
                        .experts = 32,
                        .prefix = "backbone.layers.",
                        .bank = "mixer.switch_mlp",
                        .layer_id = layer_ids,
                        .layer_experts = layer_e};
  qd_moe_map map;
  CHECK(qd_moe_map_open(ck, &no_pad, &map, err, sizeof err) == -1);
  CHECK(strstr(err, "uniform") != NULL);

  // Reject mismatched quantization ratio even when layer_inter is supplied.
  const uint32_t bad_i[2] = {256, 256};
  qd_moe_spec bad_ratio = no_pad;
  bad_ratio.layer_inter = bad_i;
  CHECK(qd_moe_map_open(ck, &bad_ratio, &map, err, sizeof err) == -1);
  CHECK(strstr(err, "matching quantization") != NULL);

  qd_moe_spec spec = no_pad;
  spec.layer_inter = layer_i;
  CHECK(!qd_moe_map_open(ck, &spec, &map, err, sizeof err));
  CHECK(map.files.parts == 6 && map.files.layer_bytes != NULL);
  CHECK(map.files.bytes[0][0] == 256);

  mem_host h = {0};
  qd_expert_host host = {.context = &h, .buffer = make_buffer};
  uint64_t least = qd_expert_store_least(&map.files);
  qd_expert_store *store = qd_expert_store_open(&map.files, least, &host, err, sizeof err);
  CHECK(store != NULL);

  for (uint32_t l = 0; l < 2; ++l) {
    qd_matrix fc1 = {0}, fc2 = {0};
    qd_moe_bind_2(store, &map, l, &fc1, &fc2);
    CHECK(fc1.weight == qd_expert_store_buffer(store, l, 0));
    CHECK(fc2.biases == qd_expert_store_buffer(store, l, 5));
    uint32_t want[3] = {0, layer_e[l] / 2, layer_e[l] - 1};
    uint32_t ids[3];
    memcpy(ids, want, sizeof want);
    CHECK(!qd_moe_load_step(store, &map, l, ids, 3, err, sizeof err));
    for (uint32_t i = 0; i < 3; ++i) {
      for (uint32_t p = 0; p < 6; ++p) {
        uint32_t buf_h = qd_expert_store_buffer(store, l, p);
        uint64_t stride = map.files.bytes[0][p];
        uint64_t read_len = layer_pe[l][p % 3];
        const uint8_t *got = (const uint8_t *)h.data[buf_h] + (uint64_t)ids[i] * stride;
        for (uint64_t b = 0; b < read_len; ++b)
          CHECK(got[b] == tag_byte(l, want[i], p, b));
      }
    }
  }
  qd_expert_store_close(store);
  free_host(&h);
  qd_moe_map_free(&map);
  qd_checkpoint_close(ck);
  remove(path);
  rmdir(dir);
}

int main(void) {
  CHECK(qd_moe_is_expert_tensor("model.layers.0.mlp.experts.gate_proj.weight"));
  CHECK(qd_moe_is_expert_tensor("language_model.model.layers.3.mlp.switch_mlp.down_proj.scales"));
  CHECK(qd_moe_is_expert_tensor("backbone.layers.1.mixer.switch_mlp.fc1.weight"));
  CHECK(!qd_moe_is_expert_tensor("model.layers.0.mlp.gate.weight"));
  CHECK(!qd_moe_is_expert_tensor("model.layers.0.mlp.shared_experts.down_proj.weight"));

  run_case(QD_MOE_MLX_3, "language_model.model.layers.", "mlp.switch_mlp", 3, 512);
  run_case(QD_MOE_MXFP4_3, "model.layers.", "mlp.experts", 3, 128);
  test_mlx2_heterogeneous();
  puts("moe_experts_test: ok");
  return 0;
}
