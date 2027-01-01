// Test driver for qd_engine_stream. Each stdin line is a JSON command:
//   {"open": {"model": DIR, "metallib": PATH, "capacity": N, "chunk": N,
//             "loop_depth": N, "copy_gram": N, "expert_gib": N, "mtp": N}}
//   {"ids": [...], "max_tokens": N, "reuse": bool, "splits": [...],
//    "sampling": {"temperature": T, "top_p": P, "top_k": K, "min_p": M,
//                 "presence": R, "seed": S},
//    "stops": [...], "stop_after": N}
//   {"fixed": true, "ids": [...], "max_tokens": N} uses qd_engine_generate
//   Add "measure": true for thermal endpoints, process memory now and at its peak,
//   Metal bytes and GPU decode time.
//   Add "logits": true to return the last BF16 row as hex words, and
//   "turn_mark": N for qd_engine_request.turn_mark.
//   Add "progress": true to return the prefill boundaries reported through
//   prefill_progress, or "cancel_at": N to also cancel at the first one >= N.
//   Add "hold": N to hold the reply to a rule that depends on the IDs before
//   (allowed below), or 0 to check every ID and refuse none.
//   Add "plain": true to open for no drafts at all.
//   Add "dump": PATH to write the BF16 logits behind each output ID (uint16,
//   one row of the vocabulary per ID). Open the engine without drafts for it.
//   Add "force_ids": [...] to hold the reply to these IDs; with "dump" that
//   scores a fixed continuation.
//   {"close": true}
// and prints one JSON result line per request.
// Glimmer only: "follow_ids" feeds recorded IDs back through the mutable
// stream callback. "steps" retains each target draw and the draft counters
// immediately before replacing it, plus elapsed wall time from stream start.
// "row_file": PATH writes the BF16 scores behind every draw to PATH, with or
// without "follow_ids".
#include "../src/adapter.h"
#include "../src/engine.h"
#include "../src/int8_prefill.h"
#include "../src/stage_device.h"
#include "../src/turn_state.h"

#include <jansson.h>
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>


typedef struct {
  json_t *out;
  uint32_t stop_after;
  json_t *follow, *steps;
  const qd_engine_result *result;
  double start;
  qd_engine *engine;
  FILE *rows;
  uint32_t call, accepted; // of the block being read, for rows
  json_t *progress;
  uint32_t cancel_at;
  uint32_t preempt_at;
  int preempted;
  qd_engine *e;
  FILE *dump;
  int dump_failed;
} sink;

static int on_preempt(void *context, uint32_t generated) {
  sink *s = context;
  if (s->preempt_at && !s->preempted && generated >= s->preempt_at) {
    s->preempted = 1;
    return 1;
  }
  return 0;
}

static int on_progress(void *context, uint32_t done, uint32_t total) {
  sink *s = context;
  (void)total;
  json_array_append_new(s->progress, json_integer(done));
  return s->cancel_at && done >= s->cancel_at;
}

// A made-up qd_constraint: which IDs may come next depends on the last one and
// on the length so far. tests/constraint_gpu.py repeats the rule.
typedef struct {
  uint32_t every, last, length, refused, masks;
  uint32_t *bits;
} hold;

static int allowed(const hold *h, uint32_t id) {
  return !h->every || (id + 31u * h->last + h->length) % h->every != 0;
}

static int hold_accept(void *context, uint32_t id) {
  hold *h = context;
  if (!allowed(h, id)) {
    h->refused++;
    return 0;
  }
  h->last = id;
  h->length++;
  return 1;
}

static const uint32_t *hold_mask(void *context, uint32_t vocab) {
  hold *h = context;
  free(h->bits);
  h->bits = calloc((vocab + 31u) / 32u, sizeof *h->bits);
  for (uint32_t id = 0; h->bits && id < vocab; ++id)
    if (allowed(h, id))
      h->bits[id / 32u] |= 1u << id % 32u;
  h->masks++;
  return h->bits;
}

// "force_ids": [...] holds the reply to these IDs, in order. With "dump" and
// "plain", the dump then holds the scores behind each given ID.
typedef struct {
  uint32_t *ids, count, at;
  uint32_t *bits;
} forced;

static int forced_accept(void *context, uint32_t id) {
  forced *f = context;
  if (f->at < f->count && id != f->ids[f->at])
    return 0;
  f->at += f->at < f->count;
  return 1;
}

static const uint32_t *forced_mask(void *context, uint32_t vocab) {
  forced *f = context;
  free(f->bits);
  f->bits = calloc((vocab + 31u) / 32u, sizeof *f->bits);
  if (f->bits && f->at < f->count && f->ids[f->at] < vocab)
    f->bits[f->ids[f->at] / 32u] |= 1u << f->ids[f->at] % 32u;
  return f->bits;
}

static double seconds(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int valid_path(qd_engine *e, const json_t *path, uint32_t count) {
  uint32_t vocab = 0;
  if (!count || !json_is_array(path) || json_array_size(path) != count ||
      strcmp(qd_engine_arch(e), "muse_glimmer") || !qd_engine_logits(e, &vocab))
    return 0;
  for (uint32_t i = 0; i < count; ++i) {
    const json_t *id = json_array_get(path, i);
    if (!json_is_integer(id) || json_integer_value(id) < 0 ||
        json_integer_value(id) >= (json_int_t)vocab)
      return 0;
  }
  return 1;
}

// A verified block leaves one row of scores per input. The drafts accepted
// since it ran say which row the next ID was drawn from.
static void write_row(sink *s) {
  const uint32_t *mtp = s->result->mtp;
  if (mtp[2] != s->call) {
    s->call = mtp[2];
    s->accepted = mtp[1];
  }
  uint32_t vocab = 0;
  const uint16_t *rows = qd_engine_logits(s->engine, &vocab);
  fwrite(rows + (size_t)(mtp[1] - s->accepted) * vocab, sizeof *rows, vocab, s->rows);
}

static int emit(void *context, uint32_t *ids, uint32_t count) {
  sink *s = context;
  if (s->dump) {
    uint32_t n = 0;
    const uint16_t *row = qd_engine_logits(s->e, &n);
    // A drafted block emits several IDs but keeps one row: refuse it.
    if (count != 1 || s->result->mtp[0] || !row || fwrite(row, sizeof *row, n, s->dump) != n)
      s->dump_failed = 1;
  }
  for (uint32_t i = 0; i < count; ++i) {
    if (s->rows)
      write_row(s);
    if (s->follow) {
      json_array_append_new(s->steps, json_pack("[i,i,i,f]", (int)ids[i],
                            (int)s->result->mtp[0], (int)s->result->mtp[1],
                            seconds() - s->start));
      ids[i] = (uint32_t)json_integer_value(
          json_array_get(s->follow, json_array_size(s->out)));
    }
    json_array_append_new(s->out, json_integer(ids[i]));
  }
  return s->stop_after && json_array_size(s->out) >= s->stop_after;
}

static uint32_t *array(json_t *a, uint32_t *count) {
  *count = (uint32_t)json_array_size(a);
  uint32_t *v = calloc(*count + 1, sizeof *v);
  for (uint32_t i = 0; i < *count; ++i)
    v[i] = (uint32_t)json_integer_value(json_array_get(a, i));
  return v;
}

int main(void) {
  qd_engine *e = NULL;
  qd_turn_state *saved_turn = NULL;
  hold held = {0}; // continues when a paused turn resumes
  char *line = NULL;
  size_t cap = 0;
  ssize_t n;
  while ((n = getline(&line, &cap, stdin)) > 0) {
    json_error_t je;
    json_t *c = json_loadb(line, (size_t)n, 0, &je);
    if (!c)
      return 1;
    json_t *open = json_object_get(c, "open");
    if (open) {
      const char *model_dir = json_string_value(json_object_get(open, "model"));
      char aerr[128] = {0};
      qd_arch arch = model_dir ? qd_detect_arch(model_dir, aerr, sizeof aerr)
                               : QD_ARCH_UNKNOWN;
      int is_ink = arch == QD_ARCH_INKLING2;
      int plain = arch == QD_ARCH_NEMOTRON_H ||
                  arch == QD_ARCH_QWEN35 || arch == QD_ARCH_GEMMA4 ||
                  arch == QD_ARCH_MISTRAL5 ||
                  arch == QD_ARCH_MUSE_GLIMMER || arch == QD_ARCH_LFM3 ||
                  arch == QD_ARCH_QWEN3 || arch == QD_ARCH_LLAMA || arch == QD_ARCH_GLM ||
                  arch == QD_ARCH_GPT_OSS || arch == QD_ARCH_MISTRAL4 ||
                  arch == QD_ARCH_QWEN4_EXP || arch == QD_ARCH_DORY2;
      json_t *ld = json_object_get(open, "loop_depth");
      if (json_is_integer(ld)) {
        char depth[16];
        snprintf(depth, sizeof depth, "%d", (int)json_integer_value(ld));
        setenv("QUENCH_LOOP_DEPTH", depth, 1);
      }
      const char *kv = json_string_value(json_object_get(open, "kv_cache"));
      // STREAM_CLI_KV_CACHE supplies a default, so wrapper tests that open
      // their own engines (prefill_cancel_test.py) can run with NVFP4 KV.
      if (!kv)
        kv = getenv("STREAM_CLI_KV_CACHE");
      const char *df = json_string_value(json_object_get(open, "dflash"));
      // "prefill": "auto", "bf16" or "int8"; STREAM_CLI_PREFILL is its default.
      const char *precision = json_string_value(json_object_get(open, "prefill"));
      if (!precision)
        precision = getenv("STREAM_CLI_PREFILL");
      qd_prefill prefill = QD_PREFILL_DEFAULT;
      if (precision && qd_prefill_parse(precision, &prefill)) {
        fputs("invalid prefill (auto, bf16 or int8)\n", stderr);
        return 1;
      }
      int kv_mode = 0;
      if (kv)
        (void)qd_kv_parse(kv, &kv_mode);
      qd_engine_options o = {
          .capacity = (uint32_t)json_integer_value(json_object_get(open, "capacity")),
          .chunk = (uint32_t)json_integer_value(json_object_get(open, "chunk")),
          .depth = (is_ink || df || plain) ? 0 : 2, .batch_verify = !plain,
          .vocab_limit = (is_ink || df || plain) ? 0 : 32768,
          .copy_gram = plain ? 0 : 8, .prewarm = 1, .overlap = 1,
          .scratch_limit = (uint64_t)json_integer_value(
              json_object_get(open, "scratch_limit")),
          .prefix_dir = json_string_value(json_object_get(open, "prefix_dir"))
                            ? json_string_value(json_object_get(open, "prefix_dir"))
                            : json_string_value(json_object_get(open, "glimmer_prefix_dir")),
          .prefix_bytes = json_is_integer(json_object_get(open, "prefix_bytes"))
                              ? (uint64_t)json_integer_value(json_object_get(open, "prefix_bytes"))
                              : (uint64_t)json_integer_value(json_object_get(open, "glimmer_prefix_bytes")),
          .park_count = (uint32_t)json_integer_value(json_object_get(open, "park")),
          .park_bytes = (uint64_t)json_integer_value(json_object_get(open, "park_bytes")),
          .kv_cache_q4 = kv_mode, .prefill = prefill,
          .no_dspark = json_is_true(json_object_get(open, "no_dspark")),
          .dflash_max_rows = (uint32_t)json_integer_value(json_object_get(open, "dflash_max_rows")),
          .dflash_dir = df, .mtp_optional = arch == QD_ARCH_QWEN4};
      qd_qwen4_options q4 = {
          .park_tokens = (uint32_t)json_integer_value(json_object_get(open, "qwen4_park_tokens"))};
      if (arch == QD_ARCH_QWEN4 && q4.park_tokens) {
        o.ext_arch = arch;
        o.arch_ext = &q4;
      }
      // Copy drafts on the copy-only adapters ("copy_gram": N in open).
      if (arch == QD_ARCH_GEMMA4 || arch == QD_ARCH_NEMOTRON_H || arch == QD_ARCH_QWEN35 ||
          arch == QD_ARCH_MISTRAL5 || arch == QD_ARCH_MUSE_GLIMMER || arch == QD_ARCH_LFM3 ||
          arch == QD_ARCH_QWEN3 || arch == QD_ARCH_LLAMA || arch == QD_ARCH_GLM ||
          arch == QD_ARCH_GPT_OSS || arch == QD_ARCH_MISTRAL4 || arch == QD_ARCH_DORY2) {
        // STREAM_CLI_COPY_GRAM supplies a default, so wrapper tests that
        // open their own engines can run with copies on.
        const char *dflt = getenv("STREAM_CLI_COPY_GRAM");
        o.expert_bytes = (uint64_t)(json_number_value(json_object_get(open, "expert_gib")) * (1 << 30));
        json_t *cg = json_object_get(open, "copy_gram");
        o.copy_gram = json_is_integer(cg) ? (uint32_t)json_integer_value(cg)
                      : dflt                ? (uint32_t)strtoul(dflt, NULL, 10)
                                            : 0u;
        o.copy_limit = (uint32_t)json_integer_value(json_object_get(open, "copy_limit"));
        if (arch == QD_ARCH_MISTRAL5)
          o.depth = (uint32_t)json_integer_value(json_object_get(open, "mtp"));
        o.batch_verify = o.depth || o.copy_gram || (df && *df);
      }
      if (json_is_true(json_object_get(open, "plain"))) {
        o.depth = o.vocab_limit = o.copy_gram = 0;
        o.batch_verify = 0;
        o.no_dspark = is_ink; // others refuse the option
      }
      char error[512];
      e = qd_engine_open(json_string_value(json_object_get(open, "model")),
                         json_string_value(json_object_get(open, "metallib")), &o,
                         error, sizeof error);
      printf("{\"opened\": %s, \"prefill\": \"%s\"}\n", e ? "true" : "false", qd_engine_prefill(e));
      if (!e)
        fprintf(stderr, "%s\n", error);
    } else if (json_object_get(c, "close")) {
      qd_turn_state_free(saved_turn);
      saved_turn = NULL;
      qd_engine_close(e);
      e = NULL;
      puts("{\"closed\": true}");
    } else {
      uint32_t count, splits, stops;
      uint32_t *ids = array(json_object_get(c, "ids"), &count);
      uint32_t *split = array(json_object_get(c, "splits"), &splits);
      uint32_t *stop = array(json_object_get(c, "stops"), &stops);
      sink s = {.out = json_array(),
                .stop_after = (uint32_t)json_integer_value(json_object_get(c, "stop_after")),
                .follow = json_object_get(c, "follow_ids"),
                .e = e};
      const char *dump = json_string_value(json_object_get(c, "dump"));
      if (dump && !(s.dump = fopen(dump, "wb")))
        s.dump_failed = 1;
      qd_engine_request q = {
          .ids = ids, .count = count,
          .max_tokens = (uint32_t)json_integer_value(json_object_get(c, "max_tokens")),
          .stops = stop, .stop_count = stops, .emit = emit, .context = &s,
          .reuse = json_is_true(json_object_get(c, "reuse")),
          .early_mark = json_is_true(json_object_get(c, "early_mark")),
          .turn_mark = (uint32_t)json_integer_value(json_object_get(c, "turn_mark")),
          .splits = split, .split_count = splits};
      s.cancel_at = (uint32_t)json_integer_value(json_object_get(c, "cancel_at"));
      if (s.cancel_at || json_is_true(json_object_get(c, "progress"))) {
        s.progress = json_array();
        q.prefill_progress = on_progress;
      }
      s.preempt_at = (uint32_t)json_integer_value(json_object_get(c, "preempt_at"));
      qd_turn_state *new_turn = NULL;
      int new_turn_saved = 0;
      if (s.preempt_at) {
        q.preempt_check = on_preempt;
        q.turn_max_bytes = (uint64_t)json_integer_value(json_object_get(c, "turn_max_bytes"));
        q.turn_out = &new_turn;
      }
      int want_resume = json_is_true(json_object_get(c, "resume_turn"));
      if (want_resume) {
        q.resume_turn = saved_turn;
        q.turn_max_bytes = (uint64_t)json_integer_value(json_object_get(c, "turn_max_bytes"));
        q.turn_out = &new_turn;
        if (s.preempt_at)
          q.preempt_check = on_preempt;
      }
      json_t *sj = json_object_get(c, "sampling");
      qd_engine_sampling sampling = {
          .temperature = (float)json_number_value(json_object_get(sj, "temperature")),
          .top_p = (float)json_number_value(json_object_get(sj, "top_p")),
          .top_k = (uint32_t)json_integer_value(json_object_get(sj, "top_k")),
          .min_p = (float)json_number_value(json_object_get(sj, "min_p")),
          .presence = (float)json_number_value(json_object_get(sj, "presence")),
          .repetition = (float)json_number_value(json_object_get(sj, "repetition")),
          .seed = (uint64_t)json_integer_value(json_object_get(sj, "seed"))};
      if (sj)
        q.sampling = &sampling;
      const qd_constraint constraint = {&held, hold_accept, hold_mask};
      json_t *hj = json_object_get(c, "hold");
      if (hj) {
        if (!want_resume)
          held = (hold){.bits = held.bits};
        held.every = (uint32_t)json_integer_value(hj);
        q.constraint = &constraint;
      }
      forced force = {0};
      const qd_constraint force_constraint = {&force, forced_accept, forced_mask};
      json_t *fj = json_object_get(c, "force_ids");
      if (fj && !hj) {
        force.ids = array(fj, &force.count);
        q.constraint = &force_constraint;
      }
      int measure = json_is_true(json_object_get(c, "measure"));
      int initial_thermal = measure ? stage_thermal() : 0;
      qd_engine_result r;
      int status = -1;
      int fixed = json_is_true(json_object_get(c, "fixed"));
      const char *row_file = json_string_value(json_object_get(c, "row_file"));
      int invalid = (s.follow && (fixed || stops || s.stop_after ||
                                  !valid_path(e, s.follow, q.max_tokens))) ||
                    (row_file && (fixed || !e || strcmp(qd_engine_arch(e), "muse_glimmer") ||
                                  !(s.rows = fopen(row_file, "wb")))) ||
                    (want_resume && !saved_turn) || (dump && (fixed || s.dump_failed));
      s.result = &r;
      s.engine = e;
      if (s.follow && !invalid) {
        s.steps = json_array();
        s.start = seconds();
      }
      if (e && fixed && !invalid) {
        uint32_t *out = q.max_tokens <= QD_ENGINE_MAX_CAPACITY
                            ? calloc(q.max_tokens, sizeof *out) : NULL;
        if (out)
          status = qd_engine_generate(e, ids, count, q.max_tokens, out, &r);
        if (!status) {
          emit(&s, out, q.max_tokens);
          r.generated = q.max_tokens;
        }
        free(out);
      } else if (e && !invalid) {
        status = qd_engine_stream(e, &q, &r);
        if (q.resume_turn && !status) {
          qd_turn_state_free(saved_turn);
          saved_turn = NULL;
        }
        if (!status && new_turn) {
          qd_turn_state_free(saved_turn);
          saved_turn = new_turn;
          new_turn = NULL;
          new_turn_saved = 1;
        }
      }
      if (s.rows) {
        int failed = ferror(s.rows);
        if (fclose(s.rows) || failed)
          return 1;
      }
      if (s.dump && fclose(s.dump))
        s.dump_failed = 1;
      status = status || s.dump_failed;
      json_t *result = status
          ? json_pack("{s:s}", "error", s.dump_failed ? "cannot write the logits of each output ID"
                                        : invalid ? (want_resume && !saved_turn
                                                        ? "no saved turn state"
                                                        : "invalid Glimmer follow_ids or row_file")
                                                  : e ? qd_engine_error(e) : "no engine")
          : json_pack("{s:o,s:i,s:i,s:i,s:f,s:f,s:f,s:i,s:i,s:I,s:i,s:I,s:f,s:i,s:i}", "out", s.out,
                      "reused", (int)r.reused, "source", (int)r.reuse_source,
                      "generated", (int)r.generated, "first_id_s", r.first_id_s,
                      "decode_s", r.decode_wall_s, "reset_s", r.reset_s,
                      "proposed", (int)r.mtp[0], "accepted", (int)r.mtp[1],
                      "scratch", (json_int_t)r.scratch_bytes,
                      "parked", (int)r.parked,
                      "parked_bytes", (json_int_t)r.parked_bytes,
                      "park_s", r.park_s, "shared", (int)r.shared,
                      "fork", (int)r.fork);
      if (status) {
        json_decref(s.out);
        json_decref(s.steps);
        json_decref(s.progress);
      } else {
        if (s.steps)
          json_object_set_new(result, "steps", s.steps);
        if (s.progress) {
          json_object_set_new(result, "progress", s.progress);
          json_object_set_new(result, "chunks", json_integer(r.chunks));
        }
        if (new_turn_saved) {
          json_object_set_new(result, "paused", json_true());
          json_object_set_new(result, "turn_bytes",
                              json_integer((json_int_t)qd_turn_state_bytes(saved_turn)));
          json_object_set_new(result, "prompt_snapshot_bytes",
                              json_integer((json_int_t)saved_turn->prompt.bytes));
          json_object_set_new(result, "turn_mark_bytes",
                              json_integer((json_int_t)saved_turn->header.bytes));
        }
        if (s.preempted && !new_turn_saved)
          json_object_set_new(result, "pause_skipped", json_true());
      }
      if (!status && hj)
        json_object_set_new(result, "held", json_pack("[i,i,i]", (int)held.length,
                                                      (int)held.refused, (int)held.masks));
      if (!status && measure) {
        struct rusage_info_v4 usage = {0};
        if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&usage))
          return 1;
        json_object_set_new(result, "peak_bytes",
                            json_integer((json_int_t)usage.ri_lifetime_max_phys_footprint));
        json_object_set_new(result, "footprint_bytes",
                            json_integer((json_int_t)usage.ri_phys_footprint));
        json_object_set_new(result, "thermal", json_pack("[i,i]", initial_thermal, stage_thermal()));
        json_object_set_new(result, "metal_bytes", json_integer((json_int_t)stage_bytes()));
        json_object_set_new(result, "chunks", json_integer(r.chunks));
        json_object_set_new(result, "decode_gpu_s", json_real(r.decode_gpu_s));
        json_object_set_new(
            result, "experts",
            json_pack("{s:[I,I,f],s:[I,I,f]}", "prompt", (json_int_t)r.prompt_experts.used,
                      (json_int_t)r.prompt_experts.read, r.prompt_experts.wait_s, "reply",
                      (json_int_t)r.reply_experts.used, (json_int_t)r.reply_experts.read,
                      r.reply_experts.wait_s));
      }
      if (!status && json_is_true(json_object_get(c, "logits"))) {
        uint32_t nlogits = 0;
        const uint16_t *row = qd_engine_logits(e, &nlogits);
        if (row) {
          char *hex = malloc((size_t)nlogits * 4 + 1);
          if (!hex)
            return 1;
          for (uint32_t i = 0; i < nlogits; i++)
            snprintf(hex + i * 4, 5, "%04x", (unsigned)row[i]);
          json_object_set_new(result, "logits", json_stringn(hex, (size_t)nlogits * 4));
          free(hex);
        }
      }
      char *text = json_dumps(result, JSON_COMPACT);
      puts(text);
      fflush(stdout);
      free(text);
      json_decref(result);
      free(ids);
      free(split);
      free(stop);
      free(force.ids);
      free(force.bits);
    }
    fflush(stdout);
    json_decref(c);
  }
  qd_turn_state_free(saved_turn);
  qd_engine_close(e);
  free(held.bits);
  free(line);
  return 0;
}
