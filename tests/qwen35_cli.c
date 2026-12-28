// Test driver for the Qwen3.5 adapter's extensions (head restriction, hidden
// taps, per-step logits) over qd_engine_stream. Each stdin line is a JSON
// command:
//   {"open": {"model": DIR, "metallib": PATH, "capacity": N, "chunk": N,
//             "loop_depth": N, "kv_cache": "bf16"|"nvfp4"}}
//   {"ids": [...], "max_tokens": N, "splits": [...], "stops": [...],
//    "head": {"allow": [[first, last], ...], "block": [[first, last], ...]},
//    "taps": [logical layers], "logits": bool, "dump": PATH, "force": [...]}
//   {"close": true}
// and prints one JSON line per command: generated IDs, with "logits" each
// step's BF16 logits (uint16 bit patterns; with allow ranges only allowed
// entries), and with "taps" the last forward's tap rows. With "dump" the
// logits (steps x vocab) go to PATH.logits and the taps (in order, each
// rows x width, listed in "tap_shapes") to PATH.taps as raw little-endian
// uint16 instead of JSON; with "tap_steps" PATH.taps gets every step's taps,
// not only the last one's. With "force" step i continues from force[i]
// instead of the engine's choice (teacher forcing; "out" still lists the
// engine's own choices). Every command sets the head restriction and taps
// (none when absent); an engine without them (NemoChonk) fails only when a
// command asks for them.
#include "../src/adapter.h"
#include "../src/engine.h"

#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  qd_engine *e;
  json_t *out, *logits;
  FILE *dump, *taps; // taps: written after every step ("tap_steps")
  uint32_t tap_count;
  int failed;
  const uint32_t *force;
  uint32_t forced, step;
} sink;

static json_t *u16_array(const uint16_t *v, size_t n) {
  json_t *a = json_array();
  for (size_t i = 0; i < n; ++i)
    json_array_append_new(a, json_integer(v[i]));
  return a;
}

// Append the last forward's taps to f and list their sizes in shapes (each
// optional).
static int write_taps(const qd_engine *e, uint32_t taps, FILE *f, json_t *shapes) {
  int failed = 0;
  for (uint32_t i = 0; i < taps; ++i) {
    uint32_t rows = 0, width = 0;
    const uint16_t *v = qd_engine_tap(e, i, &rows, &width);
    size_t n = v ? (size_t)rows * width : 0;
    failed |= f && n && fwrite(v, sizeof *v, n, f) != n;
    if (shapes)
      json_array_append_new(shapes, json_pack("[i,i]", v ? (int)rows : 0,
                                              v ? (int)width : 0));
  }
  return failed;
}

static int emit(void *context, uint32_t *ids, uint32_t count) {
  sink *s = context;
  for (uint32_t i = 0; i < count; ++i)
    json_array_append_new(s->out, json_integer(ids[i]));
  if (count == 1 && s->step < s->forced)
    ids[0] = s->force[s->step];
  s->step += count;
  if (s->dump) {
    uint32_t n = 0;
    const uint16_t *l = qd_engine_logits(s->e, &n);
    if (!l || fwrite(l, sizeof *l, n, s->dump) != n)
      s->failed = 1;
  } else if (s->logits) {
    uint32_t n = 0;
    const uint16_t *l = qd_engine_logits(s->e, &n);
    json_array_append_new(s->logits, l ? u16_array(l, n) : json_null());
  }
  if (s->taps && write_taps(s->e, s->tap_count, s->taps, NULL))
    s->failed = 1;
  return 0;
}

static uint32_t *array(json_t *a, uint32_t *count) {
  *count = (uint32_t)json_array_size(a);
  uint32_t *v = calloc(*count + 1, sizeof *v);
  for (uint32_t i = 0; i < *count; ++i)
    v[i] = (uint32_t)json_integer_value(json_array_get(a, i));
  return v;
}

static qd_id_range *ranges(json_t *a, uint32_t *count) {
  *count = (uint32_t)json_array_size(a);
  qd_id_range *r = calloc(*count + 1, sizeof *r);
  for (uint32_t i = 0; i < *count; ++i) {
    json_t *p = json_array_get(a, i);
    r[i].first = (uint32_t)json_integer_value(json_array_get(p, 0));
    r[i].last = (uint32_t)json_integer_value(json_array_get(p, 1));
  }
  return r;
}

uint64_t stage_bytes(void);

int main(void) {
  qd_engine *e = NULL;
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
      json_t *ld = json_object_get(open, "loop_depth");
      if (json_is_integer(ld)) {
        char depth[16];
        snprintf(depth, sizeof depth, "%d", (int)json_integer_value(ld));
        setenv("QUENCH_LOOP_DEPTH", depth, 1);
      } else {
        unsetenv("QUENCH_LOOP_DEPTH");
      }
      qd_engine_options o = {
          .capacity = (uint32_t)json_integer_value(json_object_get(open, "capacity")),
          .chunk = (uint32_t)json_integer_value(json_object_get(open, "chunk")),
          .prewarm = 1};
      const char *kv = json_string_value(json_object_get(open, "kv_cache"));
      if (kv)
        (void)qd_kv_parse(kv, &o.kv_cache_q4);
      char error[512];
      e = qd_engine_open(json_string_value(json_object_get(open, "model")),
                         json_string_value(json_object_get(open, "metallib")), &o,
                         error, sizeof error);
      json_t *r = json_pack("{s:b}", "opened", e != NULL);
      if (e) {
        json_object_set_new(r, "device_bytes", json_integer((json_int_t)stage_bytes()));
        json_object_set_new(r, "logical_layers",
                            json_integer(qd_engine_logical_layers(e)));
      } else
        json_object_set_new(r, "error", json_string(error));
      char *text = json_dumps(r, JSON_COMPACT);
      puts(text);
      free(text);
      json_decref(r);
    } else if (json_object_get(c, "close")) {
      qd_engine_close(e);
      e = NULL;
      puts("{\"closed\": true}");
    } else {
      uint32_t count, splits, stops, taps, forced, na = 0, nb = 0;
      uint32_t *force = array(json_object_get(c, "force"), &forced);
      uint32_t *ids = array(json_object_get(c, "ids"), &count);
      uint32_t *split = array(json_object_get(c, "splits"), &splits);
      uint32_t *stop = array(json_object_get(c, "stops"), &stops);
      uint32_t *tap = array(json_object_get(c, "taps"), &taps);
      json_t *head = json_object_get(c, "head");
      qd_id_range *allow = ranges(json_object_get(head, "allow"), &na);
      qd_id_range *block = ranges(json_object_get(head, "block"), &nb);
      qd_head_restriction h = {allow, na, block, nb};
      const char *dump = json_string_value(json_object_get(c, "dump"));
      char dump_path[4096];
      sink s = {e, json_array(),
                json_is_true(json_object_get(c, "logits")) ? json_array() : NULL,
                NULL, NULL, taps, 0, force, forced, 0};
      FILE *tap_dump = NULL;
      if (dump) {
        snprintf(dump_path, sizeof dump_path, "%s.logits", dump);
        s.dump = fopen(dump_path, "wb");
        s.failed = !s.dump;
      }
      if (dump && taps) {
        snprintf(dump_path, sizeof dump_path, "%s.taps", dump);
        tap_dump = fopen(dump_path, "wb");
        s.failed |= !tap_dump;
        if (json_is_true(json_object_get(c, "tap_steps")))
          s.taps = tap_dump;
      }
      qd_engine_request q = {
          .ids = ids, .count = count,
          .max_tokens = (uint32_t)json_integer_value(json_object_get(c, "max_tokens")),
          .stops = stop, .stop_count = stops, .emit = emit, .context = &s,
          .splits = split, .split_count = splits};
      qd_engine_result r;
      // Every command sets the head and taps (absent keys restore the full
      // head and no taps); an engine without them fails only when asked.
      int status = !e || s.failed;
      if (!status && qd_engine_set_head(e, &h) && head)
        status = 1;
      if (!status && qd_engine_set_taps(e, tap, taps) && json_object_get(c, "taps"))
        status = 1;
      status = status || qd_engine_stream(e, &q, &r);
      if (s.dump && fclose(s.dump))
        s.failed = 1;
      status = status || s.failed;
      json_t *result;
      if (status) {
        result = json_pack("{s:s}", "error",
                           s.failed ? "cannot write the dump"
                           : e      ? qd_engine_error(e)
                                    : "no engine");
        json_decref(s.out);
        json_decref(s.logits);
      } else {
        result = json_pack("{s:o,s:i,s:i,s:f,s:f,s:I}", "out", s.out, "generated",
                           (int)r.generated, "chunks", (int)r.chunks,
                           "first_id_s", r.first_id_s, "decode_s", r.decode_wall_s,
                           "scratch", (json_int_t)r.scratch_bytes);
        if (s.logits && !dump)
          json_object_set_new(result, "logits", s.logits);
        else
          json_decref(s.logits);
        if (tap_dump) {
          json_t *shapes = json_array();
          int bad = write_taps(e, taps, s.taps ? NULL : tap_dump, shapes);
          bad |= fclose(tap_dump) != 0;
          tap_dump = NULL;
          if (bad)
            json_object_set_new(result, "error",
                                json_string("cannot write the tap dump"));
          json_object_set_new(result, "tap_shapes", shapes);
        } else if (taps) {
          json_t *t = json_array();
          for (uint32_t i = 0; i < taps; ++i) {
            uint32_t rows = 0, width = 0;
            const uint16_t *v = qd_engine_tap(e, i, &rows, &width);
            json_array_append_new(t, v ? u16_array(v, (size_t)rows * width)
                                       : json_null());
          }
          json_object_set_new(result, "taps", t);
        }
      }
      if (tap_dump)
        fclose(tap_dump);
      char *text = json_dumps(result, JSON_COMPACT);
      puts(text);
      fflush(stdout);
      free(text);
      json_decref(result);
      free(ids);
      free(split);
      free(stop);
      free(tap);
      free(force);
      free(allow);
      free(block);
    }
    fflush(stdout);
    json_decref(c);
  }
  free(line);
  qd_engine_close(e);
  return 0;
}
