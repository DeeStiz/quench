// Exercise config decoding without opening weights or a Metal device.
#include "../src/dflash.c"
#include "../src/dflash_check.c"
#include <assert.h>

static void check(json_t *root, int valid) {
  char error[256] = {0};
  qd_dflash_info df = {0};
  int rc = qd_dflash_decode_config(root, "fixture", &df, error, sizeof error);
  assert((rc == 0) == valid && (error[0] == 0) == valid);
  if (valid) {
    assert(df.tap_layers[0] == 1 && df.tap_layers[4] == 39);
    assert(df.mask_token_id == 0);
  }
}

static void check_layout(void) {
  char error[128] = {0};
  uint64_t a, b, bytes = 2ull * 256 * 2048;
  json_t *t = json_pack("{s:s,s:[ii],s:[ii]}", "dtype", "BF16", "shape",
                        256, 2048, "data_offsets", 0, (int)bytes);
  const char *name = "layers.4.self_attn.k_proj.weight";
  assert(t && !qd_draft_range(name, t, bytes, &a, &b, error, sizeof error));
  assert(!a && b == bytes && qd_dflash_layout(name, t));
  json_object_set_new(t, "shape", json_pack("[ii]", 2048, 256));
  assert(!qd_draft_range(name, t, bytes, &a, &b, error, sizeof error));
  assert(!qd_dflash_layout(name, t)); // same byte count, transposed
  json_object_set_new(t, "shape", json_pack("[iii]", 2, 2, 2048));
  assert(qd_dflash_layout("layers.0.attention_conv.base_kernel", t));
  assert(qd_draft_range(name, t, bytes, &a, &b, error, sizeof error));
  json_object_set_new(t, "shape", json_pack("[ii]", 256, 2048));
  assert(qd_draft_range(name, t, bytes - 1, &a, &b, error, sizeof error));
  json_object_set_new(t, "dtype", json_string("F16"));
  assert(qd_draft_range(name, t, bytes, &a, &b, error, sizeof error));
  json_object_set_new(t, "dtype", json_string("BF16"));
  json_object_set_new(t, "data_offsets", json_pack("[ni]", (int)bytes));
  assert(qd_draft_range(name, t, bytes, &a, &b, error, sizeof error));
  json_decref(t);
}

int main(void) {
  check_layout();
  json_t *root = json_loads(
      "{\"hidden_size\":2048,\"intermediate_size\":6144,\"num_hidden_layers\":5,"
      "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":128,"
      "\"vocab_size\":248320,\"sliding_window\":2048,\"dflash_config\":{"
      "\"block_size\":8,\"mask_token_id\":0,\"conv_kernel_size\":2,"
      "\"conv_group_size\":16,\"selector_rank\":256,\"selector_top_k\":16,"
      "\"target_layer_ids\":[0,23,27,31,38]}}", 0, NULL);
  assert(root);
  json_t *cfg = json_object_get(root, "dflash_config");
  json_t *taps = json_object_get(cfg, "target_layer_ids");
  check(root, 1);
  json_object_set_new(root, "is_causal", json_integer(1));
  check(root, 0);
  json_object_set_new(root, "is_causal", json_true());
  json_object_set_new(root, "use_gemma_norm", json_string("false"));
  check(root, 0);
  json_object_set_new(root, "use_gemma_norm", json_false());
  check(root, 1);
  json_object_del(cfg, "mask_token_id");
  check(root, 0);
  json_t *bad = json_loads("[null,false,\"0\",1.5,-1,248320]", 0, NULL);
  assert(bad);
  size_t i;
  json_t *v;
  json_array_foreach(bad, i, v) {
    json_object_set(cfg, "mask_token_id", v);
    check(root, 0);
    json_object_set_new(cfg, "mask_token_id", json_integer(0));
    json_array_set(taps, 0, v);
    check(root, 0);
  }
  json_decref(bad);
  json_array_set_new(taps, 0, json_integer(23)); // duplicate
  check(root, 0);
  json_array_set_new(taps, 0, json_integer(39)); // no layer 40 input
  check(root, 0);
  json_array_set_new(taps, 0, json_integer(INT64_MAX));
  check(root, 0);
  json_array_set_new(taps, 0, json_integer(0));
  check(root, 1);
  json_decref(root);
  puts("DFlash2 mask, flags and capture layers passed");
  return 0;
}
