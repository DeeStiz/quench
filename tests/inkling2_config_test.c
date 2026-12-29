// Pure-CPU unit tests for src/inkling2_config.c.
#include "../src/inkling2_config.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void write_json(const char *dir, const char *body) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", dir);
  FILE *f = fopen(path, "wb");
  assert(f != NULL);
  assert(fwrite(body, 1, strlen(body), f) == strlen(body));
  fclose(f);
}

int main(int argc, char **argv) {
  char tmpl[] = "/tmp/quench_ink_cfg_XXXXXX";
  char *dir = mkdtemp(tmpl);
  assert(dir != NULL);

  // 1. Valid 24-layer looped Inkling-2-Mini layout (core 4..20 x 2 passes -> 40 visits? wait 4+32+4=40, 3 passes -> 56).
  write_json(dir,
             "{\"model_type\":\"inkling2_loop\",\"text_config\":{"
             "\"hidden_size\":2304,\"num_hidden_layers\":24,\"vocab_size\":200064,"
             "\"unpadded_vocab_size\":200019,\"num_attention_heads\":24,"
             "\"num_key_value_heads\":8,\"head_dim\":128,\"d_rel\":16,"
             "\"rel_extent\":1024,\"sliding_window_size\":1024,"
             "\"n_routed_experts\":128,\"num_experts_per_tok\":8,"
             "\"intermediate_size\":768,\"n_layers_per_attn_res_block\":6,"
             "\"log_scaling_n_floor\":1024,\"rms_norm_eps\":1e-6,"
             "\"qk_l2_clip_threshold\":100.0,\"rel_l2_clip_threshold\":100.0,"
             "\"route_scale\":1.0,\"final_logit_softcapping\":30.0,"
             "\"loop_config\":{\"core_start\":4,\"core_end\":16,\"num_passes\":3,\"gate_rank\":64}"
             "}}");
  ink_config c;
  char err[256] = {0};
  assert(ink_config_load(&c, dir, 1024, err, sizeof err) == 0);
  assert(c.hidden == 2304 && c.layers == 24 && c.num_visits == 48);
  assert(c.ring_cap == 2048);
  assert(c.unpadded_vocab == 200019 && c.vocab_size == 200064);
  // Default sliding pattern: (i+1)%6 != 0 -> layers 5,11,17,23 are global.
  assert(c.layer_is_sliding[0] == 1 && c.layer_is_sliding[5] == 0);
  assert(c.layer_is_loop[3] == 0 && c.layer_is_loop[4] == 1 && c.layer_is_loop[16] == 0);
  assert(c.layer_is_boundary[0] == 1 && c.layer_is_boundary[6] == 1 && c.layer_is_boundary[5] == 0);
  assert(c.visit_phys[4] == 4 && c.visit_pass[4] == 0);
  assert(c.visit_phys[16] == 4 && c.visit_pass[16] == 1);
  assert(c.visit_phys[28] == 4 && c.visit_pass[28] == 2);
  assert(c.visit_phys[40] == 16 && c.visit_pass[40] == 0);

  // 2. Reject unsupported dimensions cleanly.
  write_json(dir, "{\"model_type\":\"inkling2_loop\",\"text_config\":{\"hidden_size\":1024,\"num_hidden_layers\":24}}");
  assert(ink_config_load(&c, dir, 512, err, sizeof err) == -1);
  assert(strstr(err, "unsupported Inkling2 dimensions") != NULL);

  // 3. A loop outside the layers, or one that unrolls past the schedule, is
  // refused before a visit is written: the bytes after the config stay as they were.
  static const struct {
    long long start, end, passes;
  } bad[] = {{1000, 1016, 3}, {100000, 100000, 1}, {-1, -1, 1},  {65, 16, 1}, {40, 40, 1},
             {25, 25, 1},     {4, 40, 1},          {4, 1000, 1}, {16, 4, 3},  {4, 16, 5},
             {0, 24, 3},      {4, 16, -1},         {4, 4, 1ll << 31}};
  static struct {
    ink_config c;
    unsigned char guard[1 << 20];
  } box;
  for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
    char body[1024];
    snprintf(body, sizeof body,
             "{\"text_config\":{\"hidden_size\":2304,\"num_hidden_layers\":24,\"num_attention_heads\":24,"
             "\"num_key_value_heads\":8,\"head_dim\":128,\"d_rel\":16,\"n_routed_experts\":128,"
             "\"num_experts_per_tok\":8,\"loop_config\":{\"core_start\":%lld,\"core_end\":%lld,"
             "\"num_passes\":%lld}}}",
             bad[i].start, bad[i].end, bad[i].passes);
    write_json(dir, body);
    memset(&box, 0xA5, sizeof box);
    err[0] = 0;
    int refused = ink_config_load(&box.c, dir, 512, err, sizeof err);
    size_t past = sizeof box.guard;
    while (past && box.guard[past - 1] == 0xA5)
      --past;
    if (past || !refused || !strstr(err, "unsupported Inkling2 loop")) {
      fprintf(stderr, "core %lld to %lld x %lld: %s, %zu bytes written past the config\n", bad[i].start,
              bad[i].end, bad[i].passes, refused ? err : "accepted", past);
      return 1;
    }
  }

  // 4. The kernels have the caps of the experts in their code, so others are refused.
  for (int other = 0; other <= 1; ++other) {
    char body[1024];
    snprintf(body, sizeof body,
             "{\"text_config\":{\"hidden_size\":2304,\"num_hidden_layers\":24,\"num_attention_heads\":24,"
             "\"num_key_value_heads\":8,\"head_dim\":128,\"d_rel\":16,\"n_routed_experts\":128,"
             "\"num_experts_per_tok\":8,\"mlp_gate_softcap\":%d,\"mlp_up_softcap\":25.0}}", 4 + other);
    write_json(dir, body);
    assert(ink_config_load(&c, dir, 512, err, sizeof err) == -other);
  }
  assert(strstr(err, "unsupported Inkling2 mlp_gate_softcap: 5"));

  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", dir);
  unlink(path);
  rmdir(dir);

  // 5. Optional real checkpoint check when directory is passed on CLI.
  for (int i = 1; i < argc; ++i) {
    assert(ink_config_load(&c, argv[i], 1024, err, sizeof err) == 0);
    assert(c.num_visits > 0 && c.num_visits <= INK_MAX_VISITS);
  }

  puts("inkling2_config_test: all checks passed");
  return 0;
}
