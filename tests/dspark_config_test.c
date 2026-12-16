// Exercise DSpark's local layer and capture numbering without GPU buffers.
#include "../src/dspark.c"
#include "../src/dspark_check.c"
#include <assert.h>

static void check(json_t *root, int valid) {
  char error[256] = {0};
  qd_dspark_config ds = {0};
  qd_dspark_lm lm = {.k = 2304, .vocab = 201024, .last_tap = 48};
  int rc = qd_dspark_decode_config(root, &ds, &lm, error, sizeof error);
  assert((rc == 0) == valid && (error[0] == 0) == valid);
  if (valid) {
    assert(ds.tap_ids[0] == 0 && ds.tap_ids[3] == 48);
    assert(ds.is_local[0] && !ds.is_local[1] && ds.is_local[2]);
  }
}

static void check_layout(void) {
  qd_dspark_config ds = {.hidden = 2304, .rank = 256, .head_dim = 128, .n_heads = 24,
                  .n_kv = 8, .unpadded_vocab = 200058, .inter = 9216};
  json_t *t = json_pack("{s:[ii]}", "shape", 201024, 256);
  const char *tokens = "markov_head.markov_w1.weight";
  assert(t && qd_dspark_layout(&ds, tokens, t)); // padded vocabulary
  json_object_set_new(t, "shape", json_pack("[ii]", 200058, 256));
  assert(qd_dspark_layout(&ds, tokens, t));
  json_object_set_new(t, "shape", json_pack("[ii]", 200057, 256));
  assert(!qd_dspark_layout(&ds, tokens, t));
  json_object_set_new(t, "shape", json_pack("[ii]", 1024, 2304));
  assert(qd_dspark_layout(&ds, "layers.0.self_attn.v_proj_ctx.weight", t));
  assert(!qd_dspark_layout(&ds, "layers.0.self_attn.q_proj.weight", t));
  json_object_set_new(t, "shape", json_pack("[ii]", 9216, 2304));
  assert(qd_dspark_layout(&ds, "layers.2.mlp.up_proj.weight", t));
  assert(!qd_dspark_layout(&ds, "layers.2.mlp.down_proj.weight", t));
  json_decref(t);
}

int main(void) {
  check_layout();
  json_t *root = json_loads(
      "{\"mtp_config\":{\"hidden_size\":2304,\"intermediate_size\":9216,"
      "\"num_hidden_layers\":3,\"num_attention_heads\":24,\"num_key_value_heads\":8,"
      "\"head_dim\":128,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000,"
      "\"local_layer_ids\":[0,2],\"sliding_window_size\":1024,\"block_size\":8,"
      "\"markov_rank\":256,\"markov_head_type\":\"rnn_hidden\","
      "\"target_layer_ids\":[0,23,41,48]}}", 0, NULL);
  assert(root);
  json_t *cfg = json_object_get(root, "mtp_config");
  json_t *taps = json_object_get(cfg, "target_layer_ids");
  json_t *locals = json_object_get(cfg, "local_layer_ids");
  check(root, 1);
  json_t *bad = json_loads("[null,true,\"0\",0.5,-1,49,4294967296]", 0, NULL);
  assert(bad);
  size_t i;
  json_t *v;
  json_array_foreach(bad, i, v) {
    json_array_set(taps, 0, v);
    check(root, 0);
    json_array_set_new(taps, 0, json_integer(0));
    json_array_set(locals, 0, v);
    check(root, 0);
    json_array_set_new(locals, 0, json_integer(0));
  }
  json_decref(bad);
  json_array_set_new(locals, 0, json_integer(3));
  check(root, 0);
  json_array_set_new(locals, 0, json_integer(0));
  const char *keys[] = {"intermediate_size", "num_attention_heads",
                        "rms_norm_eps", "rope_theta"};
  for (i = 0; i < sizeof keys / sizeof *keys; ++i) {
    json_t *saved = json_incref(json_object_get(cfg, keys[i]));
    json_object_set_new(cfg, keys[i], json_integer(0));
    check(root, 0);
    json_object_set_new(cfg, keys[i], saved);
  }
  json_object_set_new(cfg, "num_attention_heads", json_integer(65536));
  check(root, 0);
  json_object_set_new(cfg, "num_attention_heads", json_integer(4294967320LL));
  check(root, 0);
  json_object_set_new(cfg, "num_attention_heads", json_integer(24));
  check(root, 1);
  json_t *nested = json_pack("{s:O}", "text_config", root);
  check(nested, 1);
  json_decref(nested);
  json_decref(root);
  puts("DSpark dimensions, local layers and capture points passed");
  return 0;
}
