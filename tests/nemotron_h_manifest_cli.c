// CPU-only Nemotron-H checks: config.json and every tensor role against the
// index and safetensors headers. Never opens Metal or maps tensor payloads.
//
// nemotron_h_manifest_cli MODEL_DIR  -> one JSON line; exit 0 when it passes.
#include "../src/nemotron_h.h"

#include <math.h>
#include <stdio.h>

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: nemotron_h_manifest_cli MODEL_DIR\n");
    return 2;
  }
  nh_config c;
  nh_manifest m;
  char error[512];
  if (nh_config_load(argv[1], &c, error, sizeof error) ||
      nh_manifest_check(argv[1], &c, &m, error, sizeof error)) {
    fprintf(stderr, "nemotron_h: %s\n", error);
    return 1;
  }
  printf("{\"layers\": %u, \"mamba\": %u, \"attention\": %u, \"moe\": %u, "
         "\"attention_layers\": [",
         c.layers, c.n_mamba, c.n_attn, c.n_moe);
  for (uint32_t i = 0, k = 0; i < c.layers; ++i)
    if (c.kind[i] == '*')
      printf("%s%u", k++ ? ", " : "", i);
  printf("], \"hidden\": %u, \"vocab\": %u, \"d_inner\": %u, \"conv_dim\": %u, "
         "\"in_proj\": %u, \"experts\": %u, \"top_k\": %u, \"eos\": [",
         c.hidden, c.vocab, nh_d_inner(&c), nh_conv_dim(&c), nh_in_proj(&c),
         c.n_experts, c.top_k);
  for (uint32_t i = 0; i < c.eos_count; ++i)
    printf("%s%u", i ? ", " : "", c.eos[i]);
  printf("], \"dt_limit\": [%g, %s], \"tensors\": %u, \"bound\": %u, "
         "\"mtp_declared\": %u, \"mtp_tensors\": %u, \"backbone_bytes\": %llu}\n",
         (double)c.dt_lo, isinf(c.dt_hi) ? "\"inf\"" : "finite", m.tensors,
         m.matched, c.mtp_layers, m.mtp, (unsigned long long)m.backbone_bytes);
  return 0;
}
