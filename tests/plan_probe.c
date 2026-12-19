// GPU memory probe for the planner (src/model_plan.c): opens an engine with
// the options quench-server uses for its family, prefills a prompt long
// enough to reach the chunk's scratch, and prints Metal's allocation and the
// process footprint as one JSON line.
//   plan_probe MODEL METALLIB CAPACITY CHUNK bf16|nvfp4 PROMPT TOKENS [DFLASH_DIR]
#include "../src/adapter.h"
#include "../src/provider_policy.h"

#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint64_t stage_bytes(void);

static uint64_t footprint(void) {
  task_vm_info_data_t info;
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count))
    return 0;
  return info.phys_footprint;
}

int main(int argc, char **argv) {
  if (argc != 8 && argc != 9) {
    fprintf(stderr, "usage: %s MODEL METALLIB CAPACITY CHUNK bf16|nvfp4 "
                    "PROMPT TOKENS [DFLASH_DIR]\n", argv[0]);
    return 2;
  }
  char error[512] = {0};
  qd_arch arch = qd_detect_arch(argv[1], error, sizeof error);
  if (arch == QD_ARCH_UNKNOWN) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  const qd_provider_policy *pol = qd_provider_policy_for_arch(arch);
  const char *dflash = argc == 9 ? argv[8] : NULL;
  char *end;
  unsigned long tokens_arg = strtoul(argv[7], &end, 10);
  if (*end || !tokens_arg || tokens_arg > 4096) {
    fprintf(stderr, "TOKENS must be 1-4096 (argument order changed: PROMPT TOKENS [DFLASH_DIR])\n");
    return 2;
  }
  uint32_t tokens = (uint32_t)tokens_arg;
  int mtp = pol->default_mtp_depth && !dflash;
  uint32_t prompt = (uint32_t)strtoul(argv[6], NULL, 10);
  qd_engine_options o = {.capacity = (uint32_t)strtoul(argv[3], NULL, 10),
                         .chunk = (uint32_t)strtoul(argv[4], NULL, 10),
                         .depth = mtp ? pol->default_mtp_depth : 0,
                         .batch_verify = pol->batch_verify,
                         .vocab_limit = mtp ? pol->default_mtp_vocab_limit : 0,
                         .copy_gram = pol->default_copy_gram,
                         .prewarm = 1,
                         .overlap = pol->overlap,
                         .kv_cache_q4 = !strcmp(argv[5], "nvfp4"),
                         .dflash_dir = dflash};
  if (arch == QD_ARCH_QWEN4) {
    o.mtp_optional = 1;
    qd_engine_resolve_mtp(argv[1], &o);
  }
  uint64_t before = footprint();
  qd_engine *e = qd_engine_open(argv[1], argv[2], &o, error, sizeof error);
  if (!e) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  uint64_t opened = stage_bytes(), opened_fp = footprint();
  uint32_t *ids = calloc(prompt ? prompt : 1, sizeof *ids);
  uint32_t *out = calloc(tokens ? tokens : 1, sizeof *out);
  for (uint32_t i = 0; i < prompt; ++i)
    ids[i] = 1000u + (i * 7919u) % 20000u;
  qd_engine_result r = {0};
  int rc = prompt && tokens ? qd_engine_generate(e, ids, prompt, tokens, out, &r) : 0;
  printf("{\"arch\":\"%s\",\"capacity\":%u,\"chunk\":%u,\"kv\":\"%s\","
         "\"depth\":%u,\"dflash\":%s,\"prompt\":%u,\"tokens\":%u,\"ok\":%s,"
         "\"open_bytes\":%llu,\"run_bytes\":%llu,\"scratch_bytes\":%llu,"
         "\"footprint_before\":%llu,\"footprint_open\":%llu,"
         "\"footprint_run\":%llu,\"engine_capacity\":%u}\n",
         qd_engine_arch(e), o.capacity, o.chunk, argv[5], o.depth,
         dflash ? "true" : "false", prompt, tokens, rc ? "false" : "true",
         (unsigned long long)opened, (unsigned long long)stage_bytes(),
         (unsigned long long)r.scratch_bytes, (unsigned long long)before,
         (unsigned long long)opened_fp, (unsigned long long)footprint(),
         qd_engine_capacity(e));
  if (rc)
    fprintf(stderr, "generate: %s\n", qd_engine_error(e));
  free(ids);
  free(out);
  qd_engine_close(e);
  return rc != 0;
}
