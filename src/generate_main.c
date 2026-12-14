// build/quench-generate: one greedy request from token IDs, entirely in C.
//
// quench-generate MODEL --ids ID... [--tokens N] [--chunk N (default 2,048)]
//   [--omlx-prefill-schedule] [--mtp DEPTH] [--experimental-batch-verify]
//   [--copy-drafts [GRAM]] [--copy-limit N] [--no-dspark] [--prime-parts] [--masked-attention]
//   [--experimental-draft-vocab SIZE] [--no-prewarm] [--no-overlap]
//   [--scratch-limit-gib GIB] [--metallib PATH] [--loop-depth N]
//
// Without --mtp, a request for FAST_MIN_TOKENS or more IDs, or one that sets
// batch verification, the draft vocabulary or copied drafts, decodes with the
// fastest measured configuration: --mtp 2 --experimental-batch-verify
// --experimental-draft-vocab 32768 --copy-drafts. Shorter requests decode
// plainly, since the draft head's setup costs more than it saves there.
// --mtp 0 always decodes plainly; --mtp N sets every option explicitly.
// Nemotron-H and Qwen3.5 decode plainly. --loop-depth (1-3) sets a Qwen3.5
// loop sidecar's core visits (QUENCH_LOOP_DEPTH; default the sidecar's).
//
// Prints one JSON object whose fields follow tools/native_generate.py.
#include "adapter.h"
#include "engine.h"
#include "tuning.h"

#include <jansson.h>
#include <libproc.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

int stage_thermal(void);
uint64_t stage_bytes(void);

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

enum { FAST_MIN_TOKENS = 32 };

static int usage(const char *message) {
  fprintf(stderr,
          "%s\nusage: quench-generate MODEL (--ids ID... | --ids-stdin) [--tokens N] "
          "[--chunk N] [--omlx-prefill-schedule] [--mtp DEPTH] [--dflash DIR] [--dflash-max-rows N] "
          "[--experimental-batch-verify] [--copy-drafts [GRAM]] [--copy-limit N] [--prime-parts] [--masked-attention] [--experimental-draft-vocab SIZE] "
          "[--kv-cache bf16|nvfp4] [--no-prewarm] [--no-overlap] [--scratch-limit-gib GIB] "
          "[--metallib PATH] [--no-autotune] [--optimize auto|latency|throughput|memory] [--explain] [--loop-depth N]\n",
          message);
  return 2;
}

static int number(const char *s, uint32_t *out) {
  char *end;
  unsigned long v = strtoul(s, &end, 10);
  if (!*s || *end || v > UINT32_MAX)
    return -1;
  *out = (uint32_t)v;
  return 0;
}

int main(int argc, char **argv) {
  double started = now();
  if (argc < 2)
    return usage("missing model (a folder, or a name in ~/.quench/models)");
  char model_dir[PATH_MAX], dflash_dir[PATH_MAX];
  const char *model = qd_model_dir(argv[1], model_dir, sizeof model_dir);
  qd_engine_options o = {.chunk = 2048, .prewarm = 1, .overlap = 1};
  uint32_t tokens = 8, count = 0;
  int depth_set = 0, kv_set = 0;
  tune_options tune = {0};
  uint32_t *ids = calloc(QD_ENGINE_MAX_CAPACITY, sizeof *ids);
  int from_stdin = 0;
  if (!ids)
    return usage("cannot allocate input buffer");
  char metallib[PATH_MAX];
  // Default: stages.metallib beside the executable.
  snprintf(metallib, sizeof metallib, "%s", argv[0]);
  char *slash = strrchr(metallib, '/');
  snprintf(slash ? slash + 1 : metallib,
           sizeof metallib - (size_t)(slash ? slash + 1 - metallib : 0),
           "stages.metallib");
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
    } else if (!strcmp(a, "--chunk") && i + 1 < argc) {
      tune.chunk_set = 1;
      if (number(argv[++i], &o.chunk))
        return usage("invalid --chunk");
    } else if (!strcmp(a, "--mtp") && i + 1 < argc) {
      if (number(argv[++i], &o.depth))
        return usage("invalid --mtp");
      depth_set = 1;
    } else if (!strcmp(a, "--dflash-max-rows") && i + 1 < argc) {
      if (number(argv[++i], &o.dflash_max_rows) || o.dflash_max_rows < 3 ||
          o.dflash_max_rows > 8)
        return usage("invalid --dflash-max-rows (3 to 8)");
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
    } else if (!strcmp(a, "--metallib") && i + 1 < argc) {
      snprintf(metallib, sizeof metallib, "%s", argv[++i]);
    } else if (!strcmp(a, "--kv-cache") && i + 1 < argc) {
      kv_set = 1;
      const char *v = argv[++i];
      if (!strcmp(v, "nvfp4"))
        o.kv_cache_q4 = 1;
      else if (!strcmp(v, "bf16"))
        o.kv_cache_q4 = 0;
      else
        return usage("invalid --kv-cache (use bf16 or nvfp4)");
    } else if (!strcmp(a, "--omlx-prefill-schedule")) {
      o.reserve_last = 1;
    } else if (!strcmp(a, "--copy-drafts")) {
      o.copy_gram = 8;
      if (i + 1 < argc && argv[i + 1][0] != '-' &&
          (number(argv[++i], &o.copy_gram) || !o.copy_gram || o.copy_gram > 64))
        return usage("invalid --copy-drafts");
    } else if (!strcmp(a, "--copy-limit") && i + 1 < argc) {
      if (number(argv[++i], &o.copy_limit) || !o.copy_limit || o.copy_limit > 7)
        return usage("invalid --copy-limit");
    } else if (!strcmp(a, "--experimental-batch-verify")) {
      o.batch_verify = 1;
    } else if (!strcmp(a, "--no-prewarm")) {
      o.prewarm = 0;
    } else if (!strcmp(a, "--prime-parts")) {
      o.prime_parts = 1;
    } else if (!strcmp(a, "--masked-attention")) {
      o.masked_attention = 1;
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
  char arch_err[256] = {0};
  qd_arch arch = qd_detect_arch(model, arch_err, sizeof arch_err);
  int is_inkling = arch == QD_ARCH_INKLING2;
  if (arch == QD_ARCH_GEMMA4 && getenv("QUENCH_LOOP_DEPTH"))
    return usage("Gemma 4 does not support loop depth");
  if (arch == QD_ARCH_GEMMA4) {
    if (o.copy_gram)
      o.batch_verify = 1;
  } else if (arch == QD_ARCH_NEMOTRON_H || arch == QD_ARCH_QWEN35) {
    // Plain greedy decoding only (no MTP tensors in the pinned packs, no drafts
    // yet); the adapters reject draft options with a clear error.
  } else if (is_inkling) {
    if (!depth_set && !o.dflash_dir &&
        (tokens >= FAST_MIN_TOKENS || o.batch_verify || o.copy_gram ||
         o.copy_limit)) {
      o.batch_verify = 1;
      if (!o.copy_gram)
        o.copy_gram = 8;
    }
    if (o.copy_gram)
      o.batch_verify = 1;
  } else if (!depth_set && !o.dflash_dir &&
             (tokens >= FAST_MIN_TOKENS || o.batch_verify || o.vocab_limit ||
              o.copy_gram || o.copy_limit)) {
    o.depth = 2;
    o.batch_verify = 1;
    if (!o.vocab_limit)
      o.vocab_limit = 32768;
    if (!o.copy_gram)
      o.copy_gram = 8;
  }
  if (o.no_dspark && (!is_inkling || !o.copy_gram || o.depth))
    return usage("--no-dspark requires Inkling copy drafts without positive --mtp");
  if (o.dflash_max_rows && !o.dflash_dir)
    return usage("--dflash-max-rows requires --dflash");
  if (o.dflash_dir) {
    if (o.depth)
      return usage("--dflash cannot be combined with --mtp");
    if (o.vocab_limit)
      return usage("--dflash cannot be combined with --experimental-draft-vocab");
    o.batch_verify = 1;
  }
  if (o.batch_verify && !o.depth && !o.dflash_dir &&
      !((is_inkling || arch == QD_ARCH_GEMMA4) && o.copy_gram))
    return usage("experimental batch verification requires --mtp or --dflash");
  if (o.vocab_limit && !o.depth)
    return usage("draft vocabulary requires --mtp");
  if (o.copy_limit && !o.copy_gram)
    return usage("--copy-limit requires --copy-drafts");
  if (o.copy_gram && !o.batch_verify)
    return usage("--copy-drafts requires --mtp/--dflash with batched verification");
  tune.depth_set = depth_set;
  if (arch == QD_ARCH_QWEN4) {
    if (!kv_set)
      o.kv_cache_q4 = tune_default_nvfp4();
    if (o.masked_attention)
      o.kv_cache_q4 = 0;
    tune_apply(tune, model, metallib, &o);
  }
  if (count <= 4096 && o.short_chunk && o.short_chunk < o.chunk)
    o.chunk = o.short_chunk;
  // A chunk longer than the prompt prefills the same single chunk; size the
  // engine's I/O buffers for the prompt instead.
  if (o.chunk > count)
    o.chunk = count;
  if (!qd_request_fits(QD_ENGINE_MAX_CAPACITY, count, tokens)) {
    fprintf(stderr, "the request must stay below position %u\n", QD_ENGINE_MAX_CAPACITY);
    free(ids);
    return 1;
  }
  o.capacity = count + tokens - 1;
  int thermal[2] = {stage_thermal(), 0};
  char error[512];
  qd_engine *e = qd_engine_open(model, metallib, &o, error, sizeof error);
  if (!e) {
    fprintf(stderr, "quench-generate: %s\n", error);
    return 1;
  }
  double ready = now();
  uint32_t *out = calloc(tokens, sizeof *out);
  qd_engine_result r;
  if (!out || qd_engine_generate(e, ids, count, tokens, out, &r)) {
    fprintf(stderr, "quench-generate: %s\n", out ? qd_engine_error(e) : "out of memory");
    qd_engine_close(e);
    return 1;
  }
  thermal[1] = stage_thermal();
  printf("{\"generated_ids\": [");
  for (uint32_t i = 0; i < tokens; ++i)
    printf("%s%u", i ? ", " : "", out[i]);
  printf("], \"prompt_ids\": %u, \"chunk\": %u, \"prefill_chunks\": %u, "
         "\"mtp_depth\": %u, ",
         count, o.chunk, r.chunks,
         o.dflash_dir ? (o.dflash_max_rows ? o.dflash_max_rows - 1 : 7u) : o.depth);
  int has_draft = o.depth || o.dflash_dir ||
                  ((is_inkling || arch == QD_ARCH_GEMMA4) && o.copy_gram);
  if (has_draft)
    printf(
        "\"mtp\": {\"verifier\": \"%s\", \"proposed\": %u, \"accepted\": %u, "
        "\"target_calls\": %u, \"verification_blocks\": %u, "
        "\"replayed_prefixes\": 0",
        (is_inkling || arch == QD_ARCH_GEMMA4)
            ? qd_engine_draft_mode(e)
            : (o.dflash_dir
                   ? "dflash2"
                   : (o.batch_verify ? "experimental_batch" : "single_row")),
        r.mtp[0], r.mtp[1], r.mtp[2], r.mtp[3]);
  if (has_draft && o.copy_gram)
    printf(", \"copy_gram\": %u, \"copy_blocks\": %u, \"copy_proposed\": %u, "
           "\"copy_accepted\": %u",
           o.copy_gram, r.copy[0], r.copy[1], r.copy[2]);
  if (has_draft && !is_inkling && arch != QD_ARCH_GEMMA4)
    printf("}, \"draft_vocab_limit\": %u, ",
           o.vocab_limit ? o.vocab_limit : 248320);
  else if (has_draft)
    printf("}, \"draft_vocab_limit\": null, ");
  else
    printf("\"mtp\": null, \"draft_vocab_limit\": null, ");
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
         "\"peak_process_bytes\": %llu}\n",
         r.variants, r.evictions, r.overlapped, thermal[0], thermal[1],
         (unsigned long long)peak_footprint());
  qd_engine_close(e);
  free(out);
  free(ids);
  return 0;
}
