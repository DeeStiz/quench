// Pure-CPU unit tests for src/turn_state.c.
#include "../src/turn_state.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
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
