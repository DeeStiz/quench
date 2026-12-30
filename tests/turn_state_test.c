// Pure-CPU unit tests for src/turn_state.c.
#include "../src/turn_state.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned releases;

static void drop_prompt(void *slot) {
  free(*(uint8_t **)slot);
  ++releases;
}

static void optional_marks(void) {
  qd_turn_state *ts = qd_turn_state_new();
  assert(ts);
  ts->prompt_count = 8;
  uint64_t base = qd_turn_state_bytes(ts);
  uint8_t *live = malloc(32);
  assert(live);
  memset(live, 0x33, 32);
  assert(!qd_turn_state_mark(ts, 0, 8, 32, &live) && live); // reuse disabled
  ts->reuse = 1;
  assert(!qd_turn_state_mark(ts, base - 1, 8, 32, &live) && live);
  assert(!qd_turn_state_mark(ts, base + 31, 8, 32, &live) && live);
  assert(!qd_turn_state_mark(ts, 0, 9, 32, &live) && live);
  assert(qd_turn_state_mark(ts, base + 32, 8, 32, &live) && !live);
  assert(!qd_turn_state_mark(ts, 0, 8, 32, NULL)); // never overwrite
  assert(!qd_turn_state_mark(ts, base + 63, 4, 32, NULL));
  assert(qd_turn_state_mark(ts, base + 64, 4, 32, NULL));
  assert(qd_turn_state_bytes(ts) == base + 64);
  assert(!qd_turn_mark_restore(&ts->prompt, &live, 31) && !live);
  uint8_t *held = ts->prompt.data;
  assert(qd_turn_mark_restore(&ts->prompt, &live, 32) == 8);
  assert(live == held && !ts->prompt.data && qd_turn_state_bytes(ts) == base + 32);
  qd_turn_state_free(ts);
  assert(live[0] == 0x33 && live[31] == 0x33);
  free(live);

  ts = qd_turn_state_new();
  assert(ts);
  ts->prompt_count = 8;
  ts->reuse = 1;
  uint16_t scores[] = {41, 53, 11}, restored[3] = {0};
  uint32_t token = 0;
  qd_turn_save_logits(ts, 0, 7, 1, scores, 3);
  assert(!ts->prompt.data);
  qd_turn_save_logits(ts, 0, 8, 1, scores, 3);
  assert(!qd_turn_restore_logits(ts, &token, restored, 2));
  assert(qd_turn_restore_logits(ts, &token, restored, 3) == 8);
  assert(token == 1 && !memcmp(scores, restored, sizeof scores));
  qd_turn_state_free(ts);

  // A multi-buffer snapshot moves once, and the adapter frees the previous
  // resident slot. Dropping a second pause frees its nested allocation too.
  ts = qd_turn_state_new();
  assert(ts);
  ts->prompt_count = 8;
  ts->reuse = 1;
  live = malloc(32);
  assert(live);
  live[0] = 7;
  uint64_t need = base + sizeof live + 32;
  qd_turn_move_prompt(ts, need - 1, &live, sizeof live, 32, drop_prompt);
  assert(live && !ts->prompt.data && qd_turn_state_bytes(ts) == base);
  qd_turn_move_prompt(ts, need, &live, sizeof live, 32, drop_prompt);
  assert(!live && ts->prompt.data && qd_turn_state_bytes(ts) == need);
  assert(!qd_turn_install_prompt(ts, &live, sizeof live + 1, drop_prompt));
  assert(!qd_turn_mark_restore(&ts->prompt, &live, sizeof live + 32));
  live = malloc(32);
  assert(qd_turn_install_prompt(ts, &live, sizeof live, drop_prompt));
  assert(live[0] == 7 && releases == 1 && qd_turn_state_bytes(ts) == base);
  assert(!qd_turn_install_prompt(ts, &live, sizeof live, drop_prompt));
  qd_turn_move_prompt(ts, need, &live, sizeof live, 32, drop_prompt);
  qd_turn_state_free(ts);
  assert(!live && releases == 2);
}

static void capture(void) {
  uint32_t prompt[] = {1, 2}, generated[] = {3, 4}, stops[] = {5, 6};
  uint32_t mtp[] = {7, 8, 9, 10}, copy[] = {11, 12, 13};
  qd_engine_sampling sampling = {.temperature = 0.7f, .seed = 17};
  qd_turn_source src = {
      .arch = 2, .capacity = 32, .pos = 3, .max_tokens = 8,
      .prompt = prompt, .prompt_count = 2, .generated = generated, .gen_count = 2,
      .stops = stops, .stop_count = 2, .sampling = &sampling, .sampler_rng = 42,
      .copy_misses = 1, .copy_pause = 3, .reuse = 1, .mtp = mtp, .copy = copy,
      .first_id_s = 0.25, .decode_gpu_s = 0.5,
  };
  uint64_t need = sizeof(qd_turn_state) + 4 * sizeof(uint32_t) + 24;
  assert(qd_turn_fits(need, 2, 2, 16, 8));
  assert(!qd_turn_fits(need - 1, 2, 2, 16, 8));
  assert(!qd_turn_fits(need, 2, 2, UINT64_MAX, 1));
  assert(!qd_turn_fits(0, 2, 2, 1, UINT64_MAX));
  qd_turn_state *ts = qd_turn_capture(&src, 16);
  assert(ts && ts->device_state && qd_turn_state_bytes(ts) == need - 8);
  prompt[0] = generated[1] = stops[0] = mtp[3] = copy[2] = 0;
  sampling.seed = 0;
  assert(!qd_turn_state_validate(ts, 2, 32, 10));
  assert(ts->ids[0] == 1 && ts->pending_id == 4 && ts->stops[0] == 5);
  assert(ts->has_sampling && ts->sampling.seed == 17 && ts->sampler_rng == 42);
  assert(ts->reuse && ts->copy_misses == 1 && ts->copy_pause == 3);
  assert(ts->stats_mtp[3] == 10 && ts->stats_copy[2] == 13);
  assert(ts->first_id_s == 0.25 && ts->decode_gpu_s == 0.5);
  qd_turn_state_free(ts);
  src.stop_count = QD_TURN_MAX_STOPS + 1;
  assert(!qd_turn_capture(&src, 0));
  src.stop_count = src.gen_count = 0;
  assert(!qd_turn_capture(&src, 0));
}

int main(void) {
  capture();
  optional_marks();
  qd_turn_state *ts = qd_turn_state_new();
  assert(ts && ts->version == QD_TURN_STATE_VERSION);

  uint32_t prompt[4] = {10, 11, 12, 13};
  uint32_t gen[3] = {20, 21, 22};
  uint8_t dev[32];
  memset(dev, 0x5a, sizeof dev);
  uint8_t carry[8] = {1, 2, 3, 4, 5, 6, 7, 8};

  ts->arch = 3;
  ts->capacity = 128;
  ts->pos = 6;
  ts->pending_id = 22;
  ts->max_tokens = 10;
  assert(qd_turn_state_set_ids(ts, prompt, 4, gen, 3) == 0);
  assert(qd_turn_state_set_bytes(&ts->device_state, &ts->device_bytes, dev, sizeof dev) == 0);
  assert(qd_turn_state_set_bytes(&ts->carry, &ts->carry_bytes, carry, sizeof carry) == 0);
  assert(qd_turn_state_bytes(ts) == sizeof(*ts) + 7 * 4 + sizeof dev + sizeof carry);
  assert(qd_turn_state_validate(ts, 3, 128, 100) == 0);
  ts->reuse = 1;
  assert(qd_turn_state_mark(ts, 0, 4, 8, NULL));
  assert(qd_turn_state_mark(ts, 0, 3, 8, NULL));
  assert(qd_turn_state_validate(ts, 3, 128, 100) == 0);
  ts->header.length = 4;
  assert(qd_turn_state_validate(ts, 3, 128, 100) != 0);
  ts->header.length = 3;
  ts->prompt.length = 5;
  assert(qd_turn_state_validate(ts, 3, 128, 100) != 0);
  ts->prompt.length = 4;

  // Reject wrong arch, capacity, vocab, mismatched pending_id or pos.
  assert(qd_turn_state_validate(ts, 4, 128, 100) != 0);
  assert(qd_turn_state_validate(ts, 3, 64, 100) != 0);
  assert(qd_turn_state_validate(ts, 3, 128, 22) != 0);
  ts->pending_id = 21;
  assert(qd_turn_state_validate(ts, 3, 128, 100) != 0);
  ts->pending_id = 22;
  ts->pos = 5;
  assert(qd_turn_state_validate(ts, 3, 128, 100) != 0);
  ts->pos = 6;
  // Already finished generation cannot be resumed.
  ts->max_tokens = 3;
  assert(qd_turn_state_validate(ts, 3, 128, 100) != 0);

  qd_turn_state_free(ts);
  puts("turn_state_test: all checks passed");
  return 0;
}
