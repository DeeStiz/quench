// build/quench-generate: one greedy request from token IDs, entirely in C.
//
// quench-generate MODEL --ids ID... [--tokens N] [--repeat N] [--chunk N (default 2,048)]
//   [--omlx-prefill-schedule] [--mtp DEPTH] [--experimental-batch-verify]
//   [--copy-drafts [GRAM]] [--copy-limit N] [--bulk-copy] [--no-dspark] [--prime-parts] [--masked-attention]
//   [--experimental-draft-vocab SIZE] [--no-prewarm] [--no-overlap]
//   [--scratch-limit-gib GIB] [--metallib PATH] [--loop-depth N]
//
// Without --mtp, a request for QD_FAST_MIN_TOKENS or more IDs, or one that sets
// batch verification, the draft vocabulary or copied drafts, decodes with the
// fastest measured configuration: --mtp 2 --experimental-batch-verify
// --experimental-draft-vocab 32768 --copy-drafts. Shorter requests decode
// plainly, since the draft head's setup costs more than it saves there.
// --mtp 0 always decodes plainly; --mtp N sets every option explicitly.
// Nemotron-H and Qwen3.5 decode plainly. --loop-depth (1-3) sets a Qwen3.5
// loop sidecar's core visits (QUENCH_LOOP_DEPTH; default the sidecar's).
//
// Prints one JSON object whose fields follow tools/native_generate.py. With
// --repeat, one per line: each request starts from an empty context.
#include "adapter.h"
#include "docs_url.h"
#include "engine.h"
#include "generate_options.h"
#include "hardware.h"
#include "q4_kv_store.h"
#include "int8_prefill.h"
#include "model_dirs.h"
#include "program_path.h"
#include "provider_policy.h"
#include "stage_device.h"
#include "tuning.h"
#include "optimization_apply.h"
#include "version.h"

#include <jansson.h>
#include <libproc.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

static uint64_t peak_footprint(void) {
  struct rusage_info_v4 usage = {0};
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&usage))
    return 0;
  return usage.ri_lifetime_max_phys_footprint;
}

static int usage(const char *message) {
  fprintf(stderr, "%s\nusage: quench-generate MODEL (--ids ID... | --ids-stdin) [options]\n"
                  "Run quench-generate --help for the options.\n", message);
  return 2;
}

static int help(void) {
  puts("usage: quench-generate MODEL (--ids ID... | --ids-stdin) [options]\n\n"
       "Runs one greedy request from token IDs and prints JSON, for tests and\n"
       "measurements. To ask a question in text, use quench run MODEL \"question\".\n"
       "Details: " QD_DOCS "fixed-token-generation.md\n\n"
       "Request\n"
       "  --ids ID...                    Prompt token IDs\n"
       "  --ids-stdin                    Read the prompt as a JSON array\n"
       "  --tokens N                     Tokens to generate (8)\n"
       "  --repeat N                     Run it N times, one line of JSON each (1)\n"
       "  --kv-cache bf16|nvfp4|q8|k8v4  Context precision (bf16)\n"
       "  --kv-backing MODE              Qwen4 experiment with --mtp 0, one request\n"
       "                                 int8 (RAM), ssd-bf16 or ssd-int8\n"
       "  --kv-hot-blocks N              Retain N selected blocks/layer for SSD (0)\n"
       "  --prefill auto|bf16|int8       Prompt precision (bf16)\n"
       "  --loop-depth N                 LoopRes depth for Sabi-Noema\n\n"
       "Drafting\n"
       "  --mtp DEPTH                    Draft with the model's own head; 0 is off. Leave it\n"
       "                                 out for the fastest setting: a DEPTH alone checks\n"
       "                                 drafts one at a time\n"
       "  --dflash DIR                   Draft with this draft model\n"
       "  --dflash-max-rows N            Most tokens checked per draft step\n"
       "  --copy-drafts [GRAM]           Draft by copying repeated text\n"
       "  --copy-limit N                 Most tokens copied per step\n"
       "  --bulk-copy                    Copy long passages in large steps\n"
       "  --no-dspark                    Ignore Inkling's DSpark draft\n"
       "  --experimental-batch-verify    Check --mtp drafts in one batch\n"
       "  --experimental-draft-vocab N   Draft from the first N token IDs\n\n"
       "Tuning and diagnostics\n"
       "  --chunk N                      Prompt tokens per step (2048)\n"
       "  --optimize MODE                auto, latency, throughput or memory\n"
       "  --no-autotune                  Ignore saved quench tune settings\n"
       "  --explain                      Print the settings tuning chose\n"
       "  --metallib PATH                Metal shader library\n"
       "  --scratch-limit-gib GIB        Limit graph scratch memory\n"
       "  --expert-memory GIB            Keep this much of the experts in memory and read the\n"
       "                                 others from the SSD (MoE models; default all)\n"
       "  --prime-parts                  Prime the MTP head eight rows at a time\n"
       "  --masked-attention             Use the reference attention plan\n"
       "  --no-prewarm                   Skip warming the GPU caches\n"
       "  --profile-prefill              Serialize GPU dispatches for a one-token profile\n"
       "  --no-overlap                   Wait for each step before the next\n"
       "  --omlx-prefill-schedule        Split the prompt as oMLX does\n"
       "  --version                      Print the version");
  return 0;
}

static int number(const char *s, uint32_t *out) {
  char *end;
  unsigned long v = strtoul(s, &end, 10);
  if (!*s || *end || v > UINT32_MAX)
    return -1;
  *out = (uint32_t)v;
  return 0;
}

// Only the separate one-token diagnostic request enables serialized counters.
static json_t *samples;
static int incomplete;
static void collect_sample(const char *name, double seconds) {
  if (!name || !*name || strlen(name) >= 47 || seconds < 0 || !(seconds < 120)) {
    incomplete = 1;
    return;
  }
  json_t *row = json_object_get(samples, name);
  if (!row && json_object_size(samples) >= 256) {
    incomplete = 1;
    return;
  }
  json_int_t count = json_integer_value(json_object_get(row, "calls"));
  double us = json_number_value(json_object_get(row, "us"));
  json_object_set_new(samples, name, json_pack("{s:I,s:f}", "calls", count + 1,
                                               "us", us + seconds * 1e6));
}

int main(int argc, char **argv) {
  int profile = 0;
  double started = now();
  if (argc == 2 && quench_is_version_flag(argv[1])) {
    quench_print_version("quench-generate");
    return 0;
  }
  if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")))
    return help();
  if (argc < 2 || argv[1][0] == '-')
    return usage("missing model (a folder, or a name in ~/.quench/models)");
  char model_dir[PATH_MAX], dflash_dir[PATH_MAX];
  const char *model = qd_model_dir(argv[1], model_dir, sizeof model_dir);
  qd_engine_options o = {.chunk = 2048, .prewarm = 1, .overlap = 1};
  uint32_t tokens = 8, count = 0, repeat = 1;
  int depth_set = 0, kv_set = 0;
  const char *backing = NULL;
  q4_kv_options kv = {0};
  tune_options tune = {0};
  uint32_t *ids = calloc(QD_ENGINE_MAX_CAPACITY, sizeof *ids);
  int from_stdin = 0;
  if (!ids)
    return usage("cannot allocate input buffer");
  char metallib[PATH_MAX];
  if (qd_beside_program("stages.metallib", metallib, sizeof metallib))
    return usage("cannot locate stages.metallib");
  for (int i = 2; i < argc; ++i) {
    const char *a = argv[i];
    if (!strcmp(a, "--no-autotune")) { tune.disabled = 1; continue; }
    if (!strcmp(a, "--explain")) { tune.explain = 1; continue; }
    if (!strcmp(a, "--optimize") && i + 1 < argc) {
      if (tune_mode(&tune, argv[++i])) return usage("invalid --optimize");
      continue;
    }
    if (!strcmp(a, "--no-dspark")) {
      o.no_dspark = 1;
    } else if (!strcmp(a, "--ids-stdin")) {
      if (count || from_stdin)
        return usage("choose one prompt source");
      from_stdin = 1;
      json_t *list = json_loadf(stdin, 0, NULL);
      if (!json_is_array(list) || json_array_size(list) > QD_ENGINE_MAX_CAPACITY)
        return usage("expected a JSON array of token IDs within capacity");
      size_t k;
      json_t *v;
      json_array_foreach(list, k, v) {
        if (!json_is_integer(v) || json_integer_value(v) < 0 || json_integer_value(v) > UINT32_MAX)
          return usage("invalid token ID");
        ids[count++] = (uint32_t)json_integer_value(v);
      }
      json_decref(list);
    } else if (!strcmp(a, "--ids")) {
      if (from_stdin)
        return usage("choose one prompt source");
      while (i + 1 < argc && argv[i + 1][0] != '-')
        if (count == QD_ENGINE_MAX_CAPACITY || number(argv[++i], &ids[count++]))
          return usage("invalid token ID");
    } else if (!strcmp(a, "--tokens") && i + 1 < argc) {
      if (number(argv[++i], &tokens) || !tokens)
        return usage("invalid --tokens");
    } else if (!strcmp(a, "--repeat") && i + 1 < argc) {
      if (number(argv[++i], &repeat) || !repeat)
        return usage("invalid --repeat");
    } else if (!strcmp(a, "--chunk") && i + 1 < argc) {
      tune.chunk_set = 1;
      if (number(argv[++i], &o.chunk))
        return usage("invalid --chunk");
    } else if (!strcmp(a, "--mtp") && i + 1 < argc) {
      if (number(argv[++i], &o.depth))
        return usage("invalid --mtp");
      depth_set = 1;
    } else if (!strcmp(a, "--dflash-max-rows") && i + 1 < argc) {
      if (number(argv[++i], &o.dflash_max_rows) || !o.dflash_max_rows)
        return usage("invalid --dflash-max-rows");
    } else if (!strcmp(a, "--dflash") && i + 1 < argc) {
      o.dflash_dir = qd_model_dir(argv[++i], dflash_dir, sizeof dflash_dir);
    } else if (!strcmp(a, "--experimental-draft-vocab") && i + 1 < argc) {
      if (number(argv[++i], &o.vocab_limit) || !o.vocab_limit)
        return usage("invalid --experimental-draft-vocab");
    } else if (!strcmp(a, "--scratch-limit-gib") && i + 1 < argc) {
      char *end;
      double gib = strtod(argv[++i], &end);
      if (*end || !(gib > 0) || gib > 1024)
        return usage("invalid --scratch-limit-gib");
      o.scratch_limit = (uint64_t)(gib * (1ull << 30));
    } else if (!strcmp(a, "--expert-memory") && i + 1 < argc) {
      char *end;
      double gib = strtod(argv[++i], &end);
      if (*end || !(gib > 0) || gib > 1024)
        return usage("invalid --expert-memory");
      o.expert_bytes = (uint64_t)(gib * (1ull << 30));
    } else if (!strcmp(a, "--metallib") && i + 1 < argc) {
      snprintf(metallib, sizeof metallib, "%s", argv[++i]);
    } else if (!strcmp(a, "--kv-backing") && i + 1 < argc) {
      backing = argv[++i];
      kv.int8 = !strcmp(backing, "int8") || !strcmp(backing, "ssd-int8");
      kv.disk = !strcmp(backing, "ssd-bf16") || !strcmp(backing, "ssd-int8");
      if (!kv.int8 && !kv.disk)
        return usage("--kv-backing requires int8, ssd-bf16 or ssd-int8");
    } else if (!strcmp(a, "--kv-hot-blocks") && i + 1 < argc) {
      if (number(argv[++i], &kv.cache_blocks) || kv.cache_blocks > 2048)
        return usage("--kv-hot-blocks must be between 0 and 2048");
    } else if (!strcmp(a, "--kv-cache") && i + 1 < argc) {
      kv_set = 1;
      if (qd_kv_parse(argv[++i], &o.kv_cache_q4))
        return usage("invalid --kv-cache (use bf16, nvfp4, q8 or k8v4)");
    } else if (!strcmp(a, "--prefill") && i + 1 < argc) {
      qd_prefill prefill;
      if (qd_prefill_parse(argv[++i], &prefill))
        return usage("invalid --prefill (use auto, bf16 or int8)");
      o.prefill = prefill;
    } else if (!strcmp(a, "--omlx-prefill-schedule")) {
      o.reserve_last = 1;
    } else if (!strcmp(a, "--bulk-copy")) {
      static const qd_qwen4_options bulk = {.bulk_copy = 1};
      o.ext_arch = QD_ARCH_QWEN4;
      o.arch_ext = &bulk;
    } else if (!strcmp(a, "--copy-drafts")) {
      tune.copy_set = 1;
      o.copy_gram = 8;
      if (i + 1 < argc && argv[i + 1][0] != '-' &&
          (number(argv[++i], &o.copy_gram) || !o.copy_gram || o.copy_gram > 64))
        return usage("invalid --copy-drafts");
    } else if (!strcmp(a, "--copy-limit") && i + 1 < argc) {
      tune.copy_set = 1;
      if (number(argv[++i], &o.copy_limit) || !o.copy_limit || o.copy_limit > 7)
        return usage("invalid --copy-limit");
    } else if (!strcmp(a, "--experimental-batch-verify")) {
      tune.copy_set = 1;
      o.batch_verify = 1;
    } else if (!strcmp(a, "--no-prewarm")) {
      o.prewarm = 0;
    } else if (!strcmp(a, "--prime-parts")) {
      o.prime_parts = 1;
    } else if (!strcmp(a, "--masked-attention")) {
      o.masked_attention = 1;
    } else if (!strcmp(a, "--profile-prefill")) {
      profile = 1;
    } else if (!strcmp(a, "--no-overlap")) {
      o.overlap = 0;
    } else if (!strcmp(a, "--loop-depth") && i + 1 < argc) {
      uint32_t d;
      if (number(argv[++i], &d) || d < 1 || d > 3)
        return usage("invalid --loop-depth (1 to 3)");
      setenv("QUENCH_LOOP_DEPTH", argv[i], 1);
    } else {
      return usage("unknown argument");
    }
  }
  if (!count)
    return usage("--ids or --ids-stdin is required");
  char arch_err[1024] = {0};
  qd_arch arch = qd_detect_arch(model, arch_err, sizeof arch_err);
  if (arch == QD_ARCH_UNKNOWN) {
    fprintf(stderr, "quench-generate: %s\n", arch_err);
    free(ids);
    return 1;
  }
  const qd_model_family *family = qd_family(arch);
  if (o.dflash_max_rows && (o.dflash_max_rows < family->dflash_min_rows ||
                            o.dflash_max_rows > family->dflash_max_rows)) {
    char message[96];
    snprintf(message, sizeof message, "invalid --dflash-max-rows (%u to %u for %s)",
             family->dflash_min_rows, family->dflash_max_rows, family->display_name);
    free(ids);
    return usage(message);
  }
  if (kv.cache_blocks && !kv.disk)
    return usage("--kv-hot-blocks requires SSD backing");
  if (backing) {
    if (arch != QD_ARCH_QWEN4 || !depth_set || o.depth || o.dflash_dir ||
        o.masked_attention || o.kv_cache_q4 || repeat != 1 || profile)
      return usage("--kv-backing requires Qwen4, --mtp 0 and a single unprofiled BF16 run");
    kv_set = 1; // Explicit backing overrides the environment default.
  }
  int standalone_copy = qd_generate_standalone_copy(arch);
  char option_err[256];
  if (qd_generate_resolve(arch, tokens, depth_set,
                          getenv("QUENCH_LOOP_DEPTH") != NULL, &o, option_err,
                          sizeof option_err))
    return usage(option_err);
  if (profile) {
    if (tokens != 1 || repeat != 1)
      return usage("--profile-prefill requires --tokens 1 and --repeat 1");
    o.overlap = 0;
  }
  tune.depth_set = depth_set;
  if (qd_provider_policy_for_arch(arch)->supports_tuning) {
    if (!kv_set)
      o.kv_cache_q4 = tune_default_nvfp4();
    if (o.masked_attention)
      o.kv_cache_q4 = 0;
  }
  qd_qwen4_options policy = {0};
  qd_apply_optimization(arch, tune, model, metallib, &o, &policy);
  if (!tune.chunk_set) {
    qd_hardware hw;
    if (!qd_hardware_probe(&hw))
      o.chunk = qd_hardware_default_chunk(o.chunk, &hw);
  }
  if (backing)
    policy.kv_backing = &kv;
  if (count <= 4096 && o.short_chunk && o.short_chunk < o.chunk)
    o.chunk = o.short_chunk;
  // A chunk longer than the prompt prefills the same single chunk; size the
  // engine's I/O buffers for the prompt instead.
  if (o.chunk > count)
    o.chunk = count;
  uint32_t limit = qd_model_positions(model);
  if (!qd_request_fits(limit, count, tokens)) {
    fprintf(stderr, "the request must stay below position %u\n", limit);
    free(ids);
    return 1;
  }
  o.capacity = count + tokens - 1;
  char error[512];
  if (arch == QD_ARCH_QWEN4)
    qd_engine_resolve_mtp(model, &o);
  qd_engine *e = qd_engine_open(model, metallib, &o, error, sizeof error);
  if (!e) {
    fprintf(stderr, "quench-generate: %s\n", error);
    return 1;
  }
  if (profile) {
    samples = json_object();
    if (!stage_profile_dispatches(1))
      stage_profile_observer(collect_sample);
    else {
      stage_profile_dispatches(0);
      incomplete = 1;
    }
    puts("{\"loaded\": true}"); // quench diagnose starts its time limit here
    fflush(stdout);
  }
  double ready = now();
  uint32_t *out = calloc(tokens, sizeof *out);
  json_t *path = json_string(metallib);
  char *library = json_dumps(path, JSON_ENCODE_ANY);
  json_decref(path);
  for (uint32_t round = 0; round < repeat; ++round) {
    int thermal[2] = {stage_thermal(), 0};
    qd_engine_result r;
    if (!out || qd_engine_generate(e, ids, count, tokens, out, &r)) {
      fprintf(stderr, "quench-generate: %s\n", out ? qd_engine_error(e) : "out of memory");
      qd_engine_close(e);
      return 1;
    }
    thermal[1] = stage_thermal();
    printf("{");
    if (profile) {
      stage_profile_dispatches(0);
      printf("\"dispatch_us\":");
      json_dumpf(samples, stdout, JSON_COMPACT);
      printf(",\"partial\":%s,", incomplete || !json_object_size(samples) ? "true" : "false");
      json_decref(samples);
    }
    printf("\"generated_ids\": [");
    for (uint32_t i = 0; i < tokens; ++i)
      printf("%s%u", i ? ", " : "", out[i]);
    printf("], \"prompt_ids\": %u, \"chunk\": %u, \"prefill_chunks\": %u, "
           "\"kv_cache\": \"%s\", \"prefill\": \"%s\", \"mtp_depth\": %u, ",
           count, o.chunk, r.chunks, qd_kv_name(o.kv_cache_q4), qd_engine_prefill(e),
           o.dflash_dir ? (o.dflash_max_rows ? o.dflash_max_rows : family->dflash_max_rows) - 1u
                        : o.depth);
    if (getenv("QUENCH_CALIBRATION_CHILD"))
      printf("\"calibration_build\": \"%s/%s\", ", QUENCH_VERSION, QUENCH_GIT_SHA);
    int has_draft = o.depth || o.dflash_dir || (standalone_copy && o.copy_gram);
    if (has_draft)
      printf(
          "\"mtp\": {\"verifier\": \"%s\", \"proposed\": %u, \"accepted\": %u, "
          "\"target_calls\": %u, \"verification_blocks\": %u, "
          "\"replayed_prefixes\": 0",
          standalone_copy
              ? qd_engine_draft_mode(e)
              : (o.dflash_dir
                     ? qd_family_draft(arch)
                     : (o.batch_verify ? "experimental_batch" : "single_row")),
          r.mtp[0], r.mtp[1], r.mtp[2], r.mtp[3]);
    if (has_draft && o.copy_gram)
      printf(", \"copy_gram\": %u, \"copy_blocks\": %u, \"copy_proposed\": %u, "
             "\"copy_accepted\": %u",
             o.copy_gram, r.copy[0], r.copy[1], r.copy[2]);
    if (has_draft && !standalone_copy && (qd_capabilities(arch) & QD_CAP_MTP))
      printf("}, \"draft_vocab_limit\": %u, ",
             o.vocab_limit ? o.vocab_limit : 248320);
    else if (has_draft)
      printf("}, \"draft_vocab_limit\": null, ");
    else
      printf("\"mtp\": null, \"draft_vocab_limit\": null, ");
    if (backing)
      printf("\"kv_backing\":\"%s\", \"kv_hot_blocks\":%u, "
             "\"kv_read_bytes\":%llu, \"kv_write_bytes\":%llu, "
             "\"kv_host_bytes\":%llu, \"kv_hits\":%llu, \"kv_misses\":%llu, ",
             backing, kv.cache_blocks, (unsigned long long)kv.stats.read_bytes,
             (unsigned long long)kv.stats.write_bytes, (unsigned long long)kv.stats.resident_bytes,
             (unsigned long long)kv.stats.hits, (unsigned long long)kv.stats.misses);
    printf("\"load_and_setup_s\": %.6f, \"bind_s\": %.6f, ", ready - started, r.bind_s);
    if (o.prewarm)
      printf("\"native_prewarm\": {\"seconds\": %.4f, \"variants\": %u}, ",
             r.prewarm_s, r.prewarm_variants);
    else
      printf("\"native_prewarm\": null, ");
    printf("\"first_id_s\": %.6f, \"prefill_chunk_s\": [", r.first_id_s);
    for (uint32_t i = 0; i < r.chunks; ++i)
      printf("%s%.6f", i ? ", " : "", r.chunk_seconds[i]);
    printf("], \"scratch_bytes\": %llu, \"decode_wall_s\": %.6f, \"decode_gpu_s\": %.6f, ",
           (unsigned long long)r.scratch_bytes, r.decode_wall_s, r.decode_gpu_s);
    if (tokens > 1)
      printf("\"decode_tokens_s\": %.4f, ", (tokens - 1) / r.decode_wall_s);
    else
      printf("\"decode_tokens_s\": null, ");
    printf("\"metal_allocated_bytes\": %llu, ", (unsigned long long)stage_bytes());
    printf("\"native_prefill\": true, \"native_variants\": %u, "
           "\"native_evictions\": %u, "
           "\"native_overlapped_verifications\": %u, \"thermal\": [%d, %d], "
           "\"peak_process_bytes\": %llu, \"shader_library\": %s}\n",
           r.variants, r.evictions, r.overlapped, thermal[0], thermal[1],
           (unsigned long long)peak_footprint(), library ? library : "null");
    fflush(stdout);
  }
  qd_engine_close(e);
  free(library);
  free(out);
  free(ids);
  return 0;
}
