// ACE stage heads from the real tokenizer (CPU; tokenizer files only).
// Usage: ace_head_cli TOKENIZER_DIR MODEL_VOCAB
// Builds ace_vocab from TOKENIZER_DIR (EOS: tokenizer_config.json eos_token),
// each stage's head restriction for a MODEL_VOCAB-logit head (ace_head.h),
// checks every ID in [0, MODEL_VOCAB) against ace_head_allows, and prints
//   {"vocab": {...}, "stages": {"plan": {"allow": [[a, b], ...],
//    "block": [...], "allowed": N, "mismatches": N}, ...}}
// Exits 1 on any mismatch.
#include "../src/ace_head.h"
#include "../src/tokenizer.h"

#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static json_t *ranges(const qd_id_range *r, uint32_t n) {
  json_t *a = json_array();
  for (uint32_t i = 0; i < n; ++i)
    json_array_append_new(a, json_pack("[I,I]", (json_int_t)r[i].first,
                                       (json_int_t)r[i].last));
  return a;
}

static int restricted_allows(const qd_head_restriction *h, uint32_t id) {
  int ok = h->allow_count == 0;
  for (uint32_t i = 0; i < h->allow_count; ++i)
    ok |= id >= h->allow[i].first && id <= h->allow[i].last;
  for (uint32_t i = 0; i < h->block_count; ++i)
    if (id >= h->block[i].first && id <= h->block[i].last)
      ok = 0;
  return ok;
}

int main(int argc, char **argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s TOKENIZER_DIR MODEL_VOCAB\n", argv[0]);
    return 2;
  }
  char error[512], path[4096];
  qt_tokenizer *t = qt_open(argv[1], error, sizeof error);
  if (!t) {
    fprintf(stderr, "%s\n", error);
    return 2;
  }
  snprintf(path, sizeof path, "%s/tokenizer_config.json", argv[1]);
  json_error_t je;
  json_t *tc = json_load_file(path, 0, &je);
  const char *eos_name = tc ? json_string_value(json_object_get(tc, "eos_token")) : NULL;
  int32_t eos = eos_name ? qt_special(t, eos_name) : -1;
  ace_vocab v;
  if (ace_vocab_init(&v, t, eos)) {
    fprintf(stderr, "ace_vocab_init failed\n");
    return 2;
  }
  uint32_t model_vocab = (uint32_t)strtoul(argv[2], NULL, 10);
  const char *names[3] = {"plan", "abc", "music"};
  json_t *out = json_pack(
      "{s:{s:I,s:I,s:I,s:I,s:I,s:[I,I],s:I,s:I}}", "vocab", "first",
      (json_int_t)v.first, "last", (json_int_t)v.last, "text_limit",
      (json_int_t)v.text_limit, "tokenizer_vocab", (json_int_t)v.vocab,
      "think_end", (json_int_t)v.think_end, "stops", (json_int_t)v.stops[0],
      (json_int_t)v.stops[1], "stop_count", (json_int_t)v.stop_count,
      "model_vocab", (json_int_t)model_vocab);
  json_t *stages = json_object();
  int bad = 0;
  for (int s = 0; s < 3; ++s) {
    ace_head h;
    if (ace_stage_head(&v, (ace_stage)s, model_vocab, &h)) {
      fprintf(stderr, "ace_stage_head(%s) failed\n", names[s]);
      return 2;
    }
    uint32_t mismatches = 0, allowed = 0;
    for (uint32_t id = 0; id < model_vocab; ++id) {
      int a = restricted_allows(&h.head, id);
      allowed += (uint32_t)a;
      mismatches += a != (int)ace_head_allows(&v, (ace_stage)s, id);
    }
    bad |= mismatches != 0;
    json_object_set_new(stages, names[s],
                        json_pack("{s:o,s:o,s:I,s:I}", "allow",
                                  ranges(h.head.allow, h.head.allow_count),
                                  "block", ranges(h.head.block, h.head.block_count),
                                  "allowed", (json_int_t)allowed, "mismatches",
                                  (json_int_t)mismatches));
  }
  json_object_set_new(out, "stages", stages);
  char *text = json_dumps(out, JSON_COMPACT);
  puts(text);
  free(text);
  json_decref(out);
  json_decref(tc);
  qt_free(t);
  return bad;
}
