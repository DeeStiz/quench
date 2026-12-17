// CPU-only Qwen3.5 checks: config.json, the loop sidecar and every tensor
// role against the safetensors headers. Never opens Metal or reads tensor
// payloads.
//
// qwen35_manifest_cli MODEL_DIR [LOOP_DEPTH] -> one JSON line; exit 0 when it
// passes.
#include "../src/qwen35.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3) {
    fprintf(stderr, "usage: qwen35_manifest_cli MODEL_DIR [LOOP_DEPTH]\n");
    return 2;
  }
  uint32_t depth = argc == 3 ? (uint32_t)strtoul(argv[2], NULL, 10) : 0;
  q35_config c;
  q35_loop l;
  q35_manifest m;
  char error[512];
  if (q35_config_load(argv[1], &c, error, sizeof error) ||
      q35_loop_load(argv[1], depth, &l, error, sizeof error) ||
      q35_manifest_check(argv[1], &c, &l, &m, error, sizeof error)) {
    fprintf(stderr, "qwen35: %s\n", error);
    return 1;
  }
  printf("{\"layers\": %u, \"linear\": %u, \"attention\": %u, "
         "\"attention_layers\": [",
         c.layers, c.n_linear, c.n_attn);
  for (uint32_t i = 0, k = 0; i < c.layers; ++i)
    if (c.kind[i] == 'A')
      printf("%s%u", k++ ? ", " : "", i);
  printf("], \"hidden\": %u, \"vocab\": %u, \"heads\": [%u, %u, %u], "
         "\"rotary\": %u, \"rope_theta\": %g, \"gdn\": [%u, %u, %u, %u], "
         "\"conv_dim\": %u, \"mlp\": %u, \"tied\": %s, \"offset_norms\": %s, "
         "\"prefix\": \"%s\", \"eos\": [",
         c.hidden, c.vocab, c.n_heads, c.n_kv, c.head_dim, c.rot_dims,
         (double)c.rope_theta, c.k_heads, c.k_dim, c.v_heads, c.v_dim,
         q35_conv_dim(&c), c.inter, c.tied ? "true" : "false",
         m.offset_norms ? "true" : "false", m.prefix);
  for (uint32_t i = 0; i < c.eos_count; ++i)
    printf("%s%u", i ? ", " : "", c.eos[i]);
  printf("], \"tensors\": %u, \"bound\": %u, \"skipped\": %u, "
         "\"bound_bytes\": %llu, \"files\": [",
         m.count, m.bound, m.skipped, (unsigned long long)m.bound_bytes);
  for (uint32_t i = 0; i < m.file_count; ++i)
    printf("%s\"%s\"", i ? ", " : "", m.files[i]);
  printf("], \"loop\": ");
  if (l.present) {
    uint16_t visits[Q35_MAX_VISITS];
    uint32_t n = q35_visits(&c, &l, visits);
    printf("{\"layout\": [%u, %u, %u], \"depth\": %u, \"default_depth\": %u, "
           "\"injection\": \"%s\", \"eps\": %g, \"initial_rows\": %u, "
           "\"logical_layers\": %u, \"core_entries\": [",
           l.layout[0], l.layout[1], l.layout[2], l.depth, l.default_depth,
           l.loopres ? "loopres" : l.ortho ? "orthoinj" : "additive", (double)l.eps, l.initial_rows, n);
    for (uint32_t v = 0; v < l.depth; ++v)
      printf("%s%u", v ? ", " : "", q35_core_entry(&l, v));
    printf("]}}\n");
  } else {
    printf("null}\n");
  }
  q35_manifest_free(&m);
  return 0;
}
