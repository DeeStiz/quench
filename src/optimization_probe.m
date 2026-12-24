#include "optimization_probe.h"
#include "optimization_score.h"
#include "optimization_policy.h"
#include "program_path.h"
#include "stage_device.h"
#include "version.h"

#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <crt_externs.h>

enum {
  PROBE_TOKENS = 40,
  PROBE_HISTORY = 16,
  PROBE_PROMPT = QD_PROBE_CAPACITY + 1 - PROBE_TOKENS - PROBE_HISTORY,
  PROBE_OUTPUT = 65536
};

static double probe_now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

// The running program defines the trust boundary. Do not follow a link for
// the helper or use a helper, directory or library writable by another user.
static int trusted_sibling(const char *path, uid_t owner, int directory) {
  struct stat st;
  if (lstat(path, &st) || st.st_uid != owner || (st.st_mode & 0022))
    return 0;
  return directory ? S_ISDIR(st.st_mode) : S_ISREG(st.st_mode);
}

enum { NARROW_PROMPT = 512, SUFFIX = 160, PROBE_TIMEOUT = -3 };
_Static_assert(QD_NARROW_CAPACITY == NARROW_PROMPT + PROBE_HISTORY + PROBE_TOKENS - 1,
               "narrow probe capacity must include the second round");

static int probe_program(const char *library, char helper[PATH_MAX]) {
  char program[PATH_MAX], stock[PATH_MAX], resolved[PATH_MAX];
  struct stat st;
  if (!library || qd_program_path(program, sizeof program) ||
      stat(program, &st) || (st.st_uid != geteuid() && st.st_uid != 0) ||
      qd_beside(program, "quench-generate", helper, PATH_MAX) ||
      qd_beside(program, "stages.metallib", stock, sizeof stock) ||
      !realpath(library, resolved) || strcmp(stock, resolved) ||
      !trusted_sibling(helper, st.st_uid, 0) ||
      !trusted_sibling(stock, st.st_uid, 0) || access(helper, X_OK))
    return -1;
  *strrchr(program, '/') = 0;
  return trusted_sibling(program, st.st_uid, 1) ? 0 : -1;
}

static uint32_t probe_vocab(const char *directory) {
  int consolidated;
  json_t *config = qd_load_model_config(directory, &consolidated, NULL, 0);
  json_t *text = json_object_get(config, "text_config");
  json_t *v = json_object_get(json_is_object(text) ? text : config, "vocab_size");
  json_int_t n = json_integer_value(v);
  json_decref(config);
  return n > 1279 && n <= UINT32_MAX ? (uint32_t)n : 0;
}

static char **probe_env(char route[static 32], const char *verifier) {
  char **environment = *_NSGetEnviron();
  size_t count = 0, n = 0;
  while (environment[count])
    ++count;
  char **env = calloc(count + 3, sizeof *env);
  if (!env)
    return NULL;
  for (size_t i = 0; i < count; ++i) {
    char *s = environment[i];
    if (!strncmp(s, "QUENCH_CALIBRATION_CHILD=", sizeof "QUENCH_CALIBRATION_CHILD=" - 1) ||
        !strncmp(s, "QUENCH_QWEN4_VERIFY=", sizeof "QUENCH_QWEN4_VERIFY=" - 1) ||
        !strncmp(s, "DYLD_", 5) || !strncmp(s, "LD_", 3))
      continue;
    env[n++] = s;
  }
  env[n++] = "QUENCH_CALIBRATION_CHILD=1";
  if (verifier) {
    snprintf(route, 32, "QUENCH_QWEN4_VERIFY=%s", verifier);
    env[n] = route;
  }
  return env;
}

static int spawn_probe(pid_t *pid, char **args, char **env, int fd[2]) {
  posix_spawn_file_actions_t actions;
  posix_spawnattr_t attributes;
  if (posix_spawn_file_actions_init(&actions))
    return -1;
  int rc = posix_spawnattr_init(&attributes);
  if (rc) {
    posix_spawn_file_actions_destroy(&actions);
    return -1;
  }
  rc = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_CLOEXEC_DEFAULT) ||
       posix_spawn_file_actions_adddup2(&actions, fd[1], STDOUT_FILENO) ||
       posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0) ||
       posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0) ||
       posix_spawn(pid, args[0], &actions, &attributes, args, env);
  posix_spawnattr_destroy(&attributes);
  posix_spawn_file_actions_destroy(&actions);
  return rc ? -1 : 0;
}

static json_t *run_probe(char **args, const char *verifier, double deadline, int *expired) {
  char route[32];
  char **env = probe_env(route, verifier);
  if (!env)
    return NULL;
  int fd[2];
  if (pipe(fd)) {
    free(env);
    return NULL;
  }
  pid_t pid;
  int failed = fd[0] <= STDERR_FILENO || fd[1] <= STDERR_FILENO ||
               fcntl(fd[0], F_SETFD, FD_CLOEXEC) ||
               fcntl(fd[1], F_SETFD, FD_CLOEXEC) ||
               fcntl(fd[0], F_SETFL, O_NONBLOCK) ||
               spawn_probe(&pid, args, env, fd);
  close(fd[1]);
  free(env);
  if (failed) {
    close(fd[0]);
    return NULL;
  }

  char output[PROBE_OUTPUT];
  size_t length = 0;
  int status = 0, eof = 0;
  pid_t ended = 0;
  while (length < sizeof output && probe_now() < deadline) {
    if (!eof) {
      ssize_t n = read(fd[0], output + length, sizeof output - length);
      if (n > 0)
        length += (size_t)n;
      else if (!n)
        eof = 1;
      else if (errno != EAGAIN && errno != EINTR)
        break;
    }
    if (!ended) {
      ended = waitpid(pid, &status, WNOHANG);
      if (ended < 0 && errno == EINTR)
        ended = 0;
      else if (ended < 0)
        break;
    }
    if (eof && ended == pid)
      break;
    struct pollfd pollfd = {fd[0], POLLIN, 0};
    double remaining = deadline - probe_now();
    if (remaining > 0 && poll(&pollfd, eof ? 0 : 1, (int)fmin(25, remaining * 1000 + 1)) < 0 &&
        errno != EINTR)
      break;
  }
  close(fd[0]);
  if (!ended) {
    *expired = length < sizeof output && probe_now() >= deadline;
    kill(pid, SIGKILL);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR)
      ;
  }
  if (!eof || ended != pid || !WIFEXITED(status) || WEXITSTATUS(status))
    return NULL;
  return json_loadb(output, length, JSON_REJECT_DUPLICATES, NULL);
}

typedef struct {
  uint32_t ids[PROBE_TOKENS];
  uint32_t copy_blocks, copy_proposed, proposed;
  const char *prefill;
  double total, first, decode;
  uint64_t peak;
} probe_sample;

static int expected_string(json_t *value, const char *expected) {
  const char *s = json_string_value(value);
  return s && !strcmp(s, expected);
}

static int sample_read(json_t *json, const qd_engine_options *e,
                       qd_candidate candidate, uint32_t depth, uint32_t count,
                       uint32_t vocab, probe_sample *out) {
  json_t *ids = json_object_get(json, "generated_ids");
  json_t *thermal = json_object_get(json, "thermal");
  json_t *mtp = json_object_get(json, "mtp");
  double first = json_number_value(json_object_get(json, "first_id_s"));
  double decode = json_number_value(json_object_get(json, "decode_wall_s"));
  uint32_t chunk = candidate.chunk < count ? candidate.chunk : count;
  const char *kv = e->kv_cache_q4 ? "nvfp4" : "bf16";
  if (!expected_string(json_object_get(json, "calibration_build"), QUENCH_VERSION "/" QUENCH_GIT_SHA) ||
      !json_is_integer(json_object_get(json, "mtp_depth")) ||
      json_array_size(ids) != PROBE_TOKENS || json_array_size(thermal) != 2 ||
      json_integer_value(json_object_get(json, "prompt_ids")) != count ||
      json_integer_value(json_object_get(json, "chunk")) != chunk ||
      json_integer_value(json_object_get(json, "mtp_depth")) != depth ||
      !expected_string(json_object_get(json, "kv_cache"), kv) ||
      !isfinite(first + decode) || first <= 0 || decode <= 0)
    return -1;
  for (size_t i = 0; i < 2; ++i) {
    json_t *t = json_array_get(thermal, i);
    if (!json_is_integer(t) || json_integer_value(t) < 0 || json_integer_value(t) >= 2)
      return -1;
  }
  for (size_t i = 0; i < PROBE_TOKENS; ++i) {
    json_t *id = json_array_get(ids, i);
    json_int_t token = json_integer_value(id);
    if (!json_is_integer(id) || token < 0 || token >= vocab)
      return -1;
    out->ids[i] = (uint32_t)token;
  }
  if ((!depth && !candidate.copy_gram && !json_is_null(mtp)) ||
      (candidate.copy_gram &&
       json_integer_value(json_object_get(mtp, "copy_gram")) != candidate.copy_gram))
    return -1;
  out->prefill = expected_string(json_object_get(json, "prefill"), "bf16") ? "bf16" :
                 expected_string(json_object_get(json, "prefill"), "int8") ? "int8" : NULL;
  if (!out->prefill)
    return -1;
  out->copy_blocks = (uint32_t)json_integer_value(json_object_get(mtp, "copy_blocks"));
  out->copy_proposed = (uint32_t)json_integer_value(json_object_get(mtp, "copy_proposed"));
  out->proposed = (uint32_t)json_integer_value(json_object_get(mtp, "proposed"));
  json_int_t gpu = json_integer_value(json_object_get(json, "metal_allocated_bytes"));
  json_int_t proc = json_integer_value(json_object_get(json, "peak_process_bytes"));
  if (gpu <= 0 || proc <= 0)
    return -1;
  out->peak = (uint64_t)(gpu > proc ? gpu : proc);
  out->first = first;
  out->decode = decode;
  out->total = first + decode;
  return 0;
}

static int measure(char *helper, char *model, const qd_engine_options *e,
                   qd_candidate candidate, uint32_t depth, const uint32_t *ids,
                   uint32_t count, uint32_t vocab, double limit, double deadline,
                   probe_sample *out) {
  char *args[PROBE_PROMPT + PROBE_HISTORY + 32];
  char values[PROBE_PROMPT + PROBE_HISTORY + 7][32];
  size_t n = 0, v = 0;
  args[n++] = helper;
  args[n++] = model;
  args[n++] = "--tokens";
  snprintf(values[v], sizeof values[v], "%d", PROBE_TOKENS);
  args[n++] = values[v++];
  args[n++] = "--chunk";
  snprintf(values[v], sizeof values[v], "%u", candidate.chunk);
  args[n++] = values[v++];
  args[n++] = "--mtp";
  snprintf(values[v], sizeof values[v], "%u", depth);
  args[n++] = values[v++];
  args[n++] = "--kv-cache";
  args[n++] = e->kv_cache_q4 ? "nvfp4" : "bf16";
  args[n++] = "--prefill";
  args[n++] = e->prefill == QD_PREFILL_AUTO ? "auto" :
              e->prefill == QD_PREFILL_INT8 ? "int8" : "bf16";
  if (depth && e->batch_verify)
    args[n++] = "--experimental-batch-verify";
  if (depth && e->vocab_limit) {
    args[n++] = "--experimental-draft-vocab";
    snprintf(values[v], sizeof values[v], "%u", e->vocab_limit);
    args[n++] = values[v++];
  }
  if (candidate.copy_gram) {
    args[n++] = "--copy-drafts";
    snprintf(values[v], sizeof values[v], "%u", candidate.copy_gram);
    args[n++] = values[v++];
    if (e->copy_limit) {
      args[n++] = "--copy-limit";
      snprintf(values[v], sizeof values[v], "%u", e->copy_limit);
      args[n++] = values[v++];
    }
    if (e->no_dspark)
      args[n++] = "--no-dspark";
  }
  if (!e->prewarm)
    args[n++] = "--no-prewarm";
  if (!e->overlap)
    args[n++] = "--no-overlap";
  if (e->reserve_last)
    args[n++] = "--omlx-prefill-schedule";
  if (e->scratch_limit) {
    args[n++] = "--scratch-limit-gib";
    snprintf(values[v], sizeof values[v], "%.17g", (double)e->scratch_limit / (1ull << 30));
    args[n++] = values[v++];
  }
  args[n++] = "--ids";
  for (uint32_t i = 0; i < count; ++i) {
    snprintf(values[v], sizeof values[v], "%u", ids[i]);
    args[n++] = values[v++];
  }
  args[n] = NULL;
  const char *verify = candidate.verifier == QD_VERIFY_FAMILY ? NULL :
                       qd_verify_name(candidate.verifier);
  double start = probe_now();
  if (start >= deadline || stage_thermal() >= 2)
    return -1;
  int expired = 0;
  json_t *json = run_probe(args, verify, fmin(start + limit, deadline), &expired);
  // Only an actual child timeout with its full allowance is evidence
  // against the incumbent. Exhausting the shared budget is inconclusive.
  if (expired && start + limit <= deadline)
    return PROBE_TIMEOUT;
  int rc = sample_read(json, e, candidate, depth, count, vocab, out);
  json_t *thermal = json_object_get(json, "thermal");
  for (size_t i = 0; i < 2; ++i)
    if (json_integer_value(json_array_get(thermal, i)) >= 2)
      rc = -2;
  json_decref(json);
  return rc;
}

// After a failed measure: 1 when time ran out, which the next start would
// probably repeat, or -1 for heat or a failed child, which may pass.
static int out_of_time(int rc, double deadline) {
  return rc != -2 && stage_thermal() < 2 &&
         (rc == PROBE_TIMEOUT || probe_now() >= deadline) ? 1 : -1;
}

static int candidate_exercised(qd_candidate c, qd_candidate base,
                               const probe_sample *r, uint32_t count) {
  uint32_t shared_chunk = c.chunk < base.chunk ? c.chunk : base.chunk;
  if (c.chunk != base.chunk && count <= shared_chunk)
    return 0;
  if (c.copy_gram && c.copy_gram != base.copy_gram && !r->copy_proposed)
    return 0;
  // At normal embedded MTP depth, a seven-row matrix block needs six
  // copied drafts. The counters prove a wide block only above this bound.
  if (c.verifier == QD_VERIFY_MATRIX && c.verifier != base.verifier &&
      (uint64_t)r->copy_proposed <= 5ull * r->copy_blocks)
    return 0;
  if (c.verifier == QD_VERIFY_ROWS_MTP && c.verifier != base.verifier &&
      r->proposed <= r->copy_proposed)
    return 0;
  return 1;
}

enum { CONFIRM_PROMPT = 2048 };
_Static_assert(CONFIRM_PROMPT <= PROBE_PROMPT, "confirmation must fit the input buffer");

static void probe_prompt(uint32_t *ids, uint32_t prompt) {
  for (uint32_t i = 0; i < prompt - SUFFIX; ++i)
    ids[i] = 1024 + ((7919 * i + i / 7) % 256);
  // Keep the same suffix for copy verification at both lengths.
  for (uint32_t i = 0; i < SUFFIX; ++i)
    ids[prompt - SUFFIX + i] = 1024 + (71 * (i % 19)) % 256;
}

// Return 1 for a confirmed win, 0 for a measured loss, -1 for no decision.
static int longer_win(const probe_sample *ref, const probe_sample *base,
                      const probe_sample *trial, int plain_decode) {
  if ((base && strcmp(ref->prefill, base->prefill)) || strcmp(ref->prefill, trial->prefill))
    return -1;
  if (memcmp(ref->ids, trial->ids, sizeof ref->ids))
    return 0;
  if (!base || memcmp(ref->ids, base->ids, sizeof ref->ids))
    return 1;
  return trial->total <= .97 * base->total && trial->first <= 1.05 * base->first &&
         trial->peak <= 1.05 * base->peak && (plain_decode || trial->decode <= 1.05 * base->decode);
}

static int global_change(qd_arch arch, uint32_t old, uint32_t next) {
  // Other Qwen4 chunk adjustments apply only to short prompts.
  return next != old && (arch != QD_ARCH_QWEN4 || next == 4);
}

// Reading both shorter prompts in half the time settles the longer one too:
// wide chunks gained 1.33 times from 512 to 2,048 rows (docs/experiments.md).
static int clear_win(const qd_probe_result *base, const qd_probe_result *trial) {
  return trial->first_s[0] <= .5 * base->first_s[0] && trial->first_s[1] <= .5 * base->first_s[1];
}

// Rule out the plans that change every prompt's chunk. The saved result then
// spares the next start a check that would not finish either.
static int keep_chunk(qd_arch arch, const qd_candidate *candidates, size_t count,
                      qd_probe_result *results) {
  for (size_t k = 1; k < count; ++k)
    if (global_change(arch, candidates[0].chunk, candidates[k].chunk))
      results[k].exercised = 0;
  return 0;
}

int qd_probe_candidates(qd_arch arch, const char *directory, const char *library,
                        const qd_engine_options *e,
                        const qd_candidate *candidates, size_t count,
                        qd_probe_result *results) {
  if (!count || count > QD_MAX_CANDIDATES)
    return -1;
  memset(results, 0, count * sizeof *results);
  if (e->dflash_dir || e->prime_parts || e->masked_attention || e->variant_limit ||
      e->capacity < SUFFIX + PROBE_HISTORY + PROBE_TOKENS - 1 ||
      stage_thermal() >= 2 || getenv("QUENCH_CALIBRATION_CHILD"))
    return -1;
  char helper[PATH_MAX], model[PATH_MAX];
  if (probe_program(library, helper) || !realpath(directory, model))
    return -1;
  uint32_t vocab = probe_vocab(model);
  if (!vocab)
    return -1;

  qd_candidate base = candidates[0];
  int narrow = 0;
  for (size_t i = 0; i < count; ++i)
    narrow |= candidates[i].chunk == 4 && base.chunk > 4;
  if (narrow && e->capacity < QD_NARROW_CAPACITY)
    return -1;
  uint32_t prompt = narrow ? NARROW_PROMPT : 256;
  for (size_t i = 0; i < count; ++i) {
    qd_candidate c = candidates[i];
    if (!c.chunk || c.chunk > 2048 || c.copy_gram > 64)
      return -1;
    if (!narrow && c.chunk != base.chunk) {
      uint32_t longer = c.chunk > base.chunk ? c.chunk : base.chunk;
      if (longer + 8 > prompt)
        prompt = longer + 8;
    }
  }
  uint32_t room = e->capacity - PROBE_TOKENS - PROBE_HISTORY + 1;
  if (prompt > room)
    prompt = room;
  uint32_t ids[PROBE_PROMPT + PROBE_HISTORY];
  probe_prompt(ids, prompt);
  uint32_t initial = prompt;
  int rescue = 0;

  double started = probe_now(), limit = narrow ? 30 : 8;
  double deadline = started + (narrow ? 100 : 30), pair = 0;
  int base_copied = 0;
  int exact[QD_MAX_CANDIDATES] = {0};
  // Reserve both reference and four-row trials before risking a slow
  // staged path. Keep the normal forward/reverse order on verified GPUs.
  size_t safe = 0;
  while (narrow && safe < count && candidates[safe].chunk != 4)
    ++safe;
  qd_candidate plain = { .chunk = narrow ? 4 : base.chunk,
                         .verifier = arch == QD_ARCH_QWEN4 ? QD_VERIFY_ROWS_ONLY : QD_VERIFY_FAMILY };
  for (int round = 0; round < 2; ++round) {
    probe_sample reference;
    int failed = measure(helper, model, e, plain, 0, ids, prompt, vocab, limit, deadline, &reference);
    if (failed)
      return out_of_time(failed, deadline);
    for (size_t i = 0; i < count; ++i) {
      size_t k = round ? count - 1 - i : i;
      if (narrow) {
        // Always exercise the rescue plan first. Reverse the remaining arms.
        k = i ? (round ? count - 1 - i : i - 1) : safe;
        if (i && k >= safe)
          ++k;
        // Leave time for the second round of the reference and the rescue plan.
        if (!round && i == 1)
          pair = probe_now() - started;
        if ((round && !results[k].total_s[0]) ||
            (!round && i && deadline - probe_now() < limit + pair + 1))
          continue;
      }
      probe_sample sample;
      qd_candidate c = candidates[k];
      int rc = measure(helper, model, e, c, e->depth, ids, prompt, vocab, limit, deadline, &sample);
      if (rc || strcmp(sample.prefill, reference.prefill)) {
        if (!k && rc == PROBE_TIMEOUT)
          rescue = 1;
        if (!narrow || rc == -2 || stage_thermal() >= 2)
          return out_of_time(rc, deadline);
        continue;
      }
      results[k].first_s[round] = sample.first;
      results[k].decode_s[round] = sample.decode;
      results[k].peak_bytes[round] = sample.peak;
      results[k].total_s[round] = sample.total;
      int same = !memcmp(sample.ids, reference.ids, sizeof sample.ids);
      if (!k && !same)
        rescue = 1;
      exact[k] = same && (!round || exact[k]);
      results[k].exact = round && exact[k];
      results[k].exercised |= candidate_exercised(c, base, &sample, prompt);
      if (!k)
        base_copied |= sample.copy_proposed != 0;
    }
    if (!round) {
      memcpy(ids + prompt, reference.ids, PROBE_HISTORY * sizeof *ids);
      prompt += PROBE_HISTORY;
    }
  }
  if (stage_thermal() >= 2 || (!narrow && probe_now() >= deadline))
    return out_of_time(0, deadline);
  for (size_t k = 1; k < count; ++k)
    if (!candidates[k].copy_gram && base.copy_gram && !base_copied)
      results[k].exercised = 0;
  if (!results[0].exact)
    return rescue ? 0 : -1;
  if (initial >= CONFIRM_PROMPT)
    return 0;

  for (size_t k = 1; k < count; ++k)
    results[k].prefill_only = qd_plain_prefill_change(e, base, candidates[k]);
  int best = qd_best_candidate(results, count);
  if (best <= 0 || !global_change(arch, base.chunk, candidates[best].chunk) ||
      clear_win(&results[0], &results[best]))
    return 0;
  if (e->capacity < CONFIRM_PROMPT + PROBE_TOKENS - 1)
    return keep_chunk(arch, candidates, count, results);

  // Only provisional global winners pay for a third length. Reuse the
  // reference and incumbent if a joint plan loses and another qualifies.
  probe_prompt(ids, CONFIRM_PROMPT);
  probe_sample ref, incumbent;
  int status = measure(helper, model, e, plain, 0, ids, CONFIRM_PROMPT, vocab, limit, deadline, &ref);
  if (status)
    goto unfinished;
  status = measure(helper, model, e, base, e->depth, ids, CONFIRM_PROMPT, vocab,
                   limit, deadline, &incumbent);
  if (status && status != PROBE_TIMEOUT)
    goto unfinished;
  while (best > 0 && global_change(arch, base.chunk, candidates[best].chunk)) {
    probe_sample trial;
    qd_candidate c = candidates[best];
    int rc = measure(helper, model, e, c, e->depth, ids, CONFIRM_PROMPT, vocab, limit, deadline, &trial);
    if (rc || stage_thermal() >= 2 || probe_now() >= deadline) {
      status = rc;
      goto unfinished;
    }
    int decision = longer_win(&ref, status ? NULL : &incumbent, &trial, results[best].prefill_only);
    if (decision < 0)
      return -1;
    if (decision && candidate_exercised(c, base, &trial, CONFIRM_PROMPT) &&
        !(base.copy_gram && !c.copy_gram && (status || !incumbent.copy_proposed)))
      break;
    results[best].exercised = 0;
    best = qd_best_candidate(results, count);
  }
  return 0;

unfinished:
  return out_of_time(status, deadline) < 0 ? -1 : keep_chunk(arch, candidates, count, results);
}

int qd_probe_narrow(const char *directory, const char *library, const qd_engine_options *e,
                    double narrow[2], double wide[2]) {
  char helper[PATH_MAX], model[PATH_MAX];
  if (stage_thermal() >= 2 || getenv("QUENCH_CALIBRATION_CHILD") ||
      probe_program(library, helper) || !realpath(directory, model))
    return -1;
  uint32_t vocab = probe_vocab(model), ids[NARROW_PROMPT];
  if (!vocab)
    return -1;
  // The short prompt is the start of the long one.
  probe_prompt(ids, NARROW_PROMPT);
  const qd_candidate plan[2] = {{.chunk = 4, .verifier = QD_VERIFY_ROWS_ONLY},
                                {.chunk = e->chunk, .verifier = QD_VERIFY_ROWS_ONLY}};
  double limit = 30, deadline = probe_now() + 100;
  probe_sample s[2];
  // The first process may read the weights from disk. Do not time it.
  int rc = measure(helper, model, e, plan[0], 0, ids, qd_narrow_lengths[0], vocab, limit, deadline, s);
  for (int n = 0; !rc && n < 2; ++n) {
    for (int i = 0; !rc && i < 2; ++i)
      rc = measure(helper, model, e, plan[i ^ n], 0, ids, qd_narrow_lengths[n], vocab, limit,
                   deadline, &s[i ^ n]);
    // Only the long prompt ends in a pattern whose continuation is clear. After
    // unrelated IDs, rounding in either step size can pick another reply.
    if (!rc && qd_narrow_lengths[n] == NARROW_PROMPT && memcmp(s[0].ids, s[1].ids, sizeof s[0].ids))
      return 1;
    narrow[n] = s[0].first;
    wide[n] = s[1].first;
  }
  return rc ? out_of_time(rc, deadline) : 0;
}
