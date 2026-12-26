// Pure-CPU unit test for src/graph_cache.c with a mock stage backend.
#include "../src/graph_cache.h"
#include "../src/stage_device.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint32_t g_live_ops;
static uint32_t g_live_params[32][8];
static uint32_t g_saved_count;
static uint32_t g_resaves;
static uint32_t g_runs;
static uint32_t g_patches;
static uint32_t g_patch_vals[16][8][8];
static uint32_t g_encoded_slots[2];
static int g_slots_busy;
static uint32_t g_slot_saved[2], g_discards, g_ran[8], g_ran_count;
static int g_commit_fails, g_build_fails_at;

uint32_t stage_op_count(void) { return g_live_ops; }
void stage_truncate_ops(uint32_t count) {
  if (count < g_live_ops)
    g_live_ops = count;
}
int stage_op_with_read_mask(const char *kernel, const uint32_t *ids,
                            uint32_t count, const uint32_t *params, uint32_t gx,
                            uint32_t gy, uint32_t gz, uint32_t width,
                            uint32_t read_mask) {
  (void)kernel, (void)ids, (void)count, (void)gx, (void)gy, (void)gz;
  (void)width, (void)read_mask;
  uint32_t idx = g_live_ops++;
  if (idx < 32 && params)
    memcpy(g_live_params[idx], params, 8 * sizeof(uint32_t));
  return 0;
}
int stage_save_range(uint32_t begin, uint32_t end) {
  assert(end > begin && end <= g_live_ops);
  uint32_t slot = g_saved_count++;
  for (uint32_t i = 0; i < end - begin && i < 8; ++i)
    memcpy(g_patch_vals[slot][i], g_live_params[begin + i], 8 * sizeof(uint32_t));
  return (int)slot;
}
int stage_resave_range(uint32_t index, uint32_t begin, uint32_t end) {
  assert(index < g_saved_count && end > begin && end <= g_live_ops);
  for (uint32_t i = 0; i < end - begin && i < 8; ++i)
    memcpy(g_patch_vals[index][i], g_live_params[begin + i], 8 * sizeof(uint32_t));
  ++g_resaves;
  return 0;
}
int stage_patch_saved_u32(uint32_t index, uint32_t op, uint32_t slot,
                          uint32_t value) {
  assert(index < g_saved_count && op < 8 && slot < 8);
  g_patch_vals[index][op][slot] = value;
  ++g_patches;
  return 0;
}
double stage_run_saved(uint32_t saved_index, const uint8_t *barrier) {
  assert(saved_index < g_saved_count && barrier != NULL);
  assert(barrier[0] == 0);
  ++g_runs;
  return 0.001;
}
int stage_encode_saved_slot(uint32_t slot, uint32_t saved_index,
                            const uint8_t *barrier) {
  assert(slot <= 1 && saved_index < g_saved_count && barrier != NULL);
  ++g_encoded_slots[slot];
  g_slot_saved[slot] = saved_index;
  return 0;
}
int stage_commit_slot(uint32_t slot) {
  assert(slot <= 1);
  if (g_commit_fails)
    return -1;
  if (g_ran_count < 8)
    g_ran[g_ran_count] = g_patch_vals[g_slot_saved[slot]][0][0];
  ++g_ran_count;
  return 0;
}
void stage_discard_slot(uint32_t slot) {
  assert(slot <= 1);
  ++g_discards;
}
double stage_wait_slot(uint32_t slot) {
  assert(slot <= 1);
  return 0.001;
}
double stage_gpu_seconds(void) { return 0.0005; }
int stage_slots_busy(void) { return g_slots_busy; }

static const qd_signature k_test_sigs[] = {
    {"gc_mock_op", 2, 2, 0},
};

static int build_row(void *engine, uint32_t pos, qd_op *ops, uint32_t *count) {
  if ((int)pos == g_build_fails_at)
    return -1;
  ops[0] = *(const qd_op *)engine;
  ops[0].params[0] = pos;
  *count = 1;
  return 0;
}

// Steps run in order whether or not they were encoded early, and one that was is
// dropped when the position moves.
static void test_steps(qd_op op) {
  qd_graph_cache c;
  qd_step_pipeline p = {0};
  qd_op ops[1];
  double gpu = 0;
  char err[256] = "";
  g_build_fails_at = -1;
  assert(!qd_graph_cache_init(&c, 2));
#define STEP(POS, MORE) qd_step_run(&c, &p, POS, MORE, build_row, &op, ops, &gpu, err, sizeof err)
  assert(!STEP(10, 1) && !p.ready); // the second bank is made while nothing runs
  assert(!STEP(11, 1) && p.ready && p.pos == 12);
  const uint32_t encoded = g_encoded_slots[0] + g_encoded_slots[1];
  assert(!STEP(12, 1) && p.ready && p.pos == 13);
  assert(g_encoded_slots[0] + g_encoded_slots[1] == encoded + 1); // only the one after it
  assert(!STEP(7, 0) && !p.ready && g_discards == 1);
  assert(g_ran_count == 4 && g_ran[0] == 10 && g_ran[1] == 11 && g_ran[2] == 12 && g_ran[3] == 7);
  g_build_fails_at = 9; // a row that can't be built early is left for its own step
  assert(!STEP(8, 1) && !p.ready && STEP(9, 0));
  g_build_fails_at = -1;
  g_commit_fails = 1;
  assert(STEP(9, 0) && strstr(err, "commit"));
  g_commit_fails = 0;
  assert(gpu > 0);
  qd_step_discard(&p);
  assert(g_discards == 1);
#undef STEP
  qd_graph_cache_free(&c);
}

int main(void) {
  assert(qd_register_signatures(k_test_sigs, 1) == 0);

  qd_graph_cache c;
  assert(qd_graph_cache_init(&c, 2) == 0);
  char err[256] = {0};
  double gpu_s = 0;

  // Preserve borrower's pending live ops around cache recording/execution.
  g_live_ops = 3;
  qd_op op_a = {.kernel = "gc_mock_op",
                .buffers = {1, 2},
                .params = {10, 20},
                .groups = {4, 1, 1},
                .count = 2,
                .width = 128};
  assert(qd_graph_cache_run(&c, &op_a, 1, &gpu_s, err, sizeof err) == 0);
  assert(g_live_ops == 3);
  assert(g_saved_count == 1 && g_runs == 1 && g_patches == 0);
  assert(qd_graph_cache_count(&c) == 1);

  // Hit same shape with updated param -> patches only changed u32 word.
  op_a.params[0] = 11;
  assert(qd_graph_cache_run(&c, &op_a, 1, &gpu_s, err, sizeof err) == 0);
  assert(g_saved_count == 1 && g_runs == 2 && g_patches == 1);
  assert(g_patch_vals[0][0][0] == 11 && g_patch_vals[0][0][1] == 20);

  // Fill second slot with distinct buffer binding.
  qd_op op_b = op_a;
  op_b.buffers[1] = 5;
  assert(qd_graph_cache_run(&c, &op_b, 1, &gpu_s, err, sizeof err) == 0);
  assert(g_saved_count == 2 && qd_graph_cache_count(&c) == 2);

  // Slot 0 in-flight hazard: attempting to encode same variant into slot 1 returns 1 (defer).
  qd_graph_variant *v_b = NULL;
  assert(qd_graph_cache_encode_slot(&c, 0, &op_b, 1, &v_b, err, sizeof err) == 0);
  assert(v_b != NULL);
  qd_graph_cache_set_in_flight(&c, v_b);
  assert(qd_graph_cache_encode_slot(&c, 1, &op_b, 1, NULL, err, sizeof err) == 1);
  // Distinct already-cached variant (op_a) CAN encode into slot 1 while op_b is in flight!
  assert(qd_graph_cache_encode_slot(&c, 1, &op_a, 1, NULL, err, sizeof err) == 0);
  assert(qd_graph_cache_wait_slot(&c, 0, &gpu_s, err, sizeof err) == 0);
  assert(c.in_flight == NULL);

  // Third distinct shape evicts LRU (op_b, since op_a was touched more recently) via resave.
  qd_op op_c = op_a;
  op_c.buffers[1] = 9;
  assert(qd_graph_cache_run(&c, &op_c, 1, &gpu_s, err, sizeof err) == 0);
  assert(c.evictions == 1 && g_resaves == 1 && g_saved_count == 2);

  // Dual-bank same-variant overlap: once bank 1 is lazily populated while idle,
  // slot 0 and slot 1 ping-pong on the SAME variant shape with disjoint banks!
  qd_graph_variant *v_c0 = NULL, *v_c1 = NULL;
  op_c.params[0] = 100;
  assert(qd_graph_cache_encode_slot(&c, 0, &op_c, 1, &v_c0, err, sizeof err) == 0);
  assert(v_c0 != NULL && v_c0->saved[0] >= 0 && v_c0->saved[1] < 0);
  qd_graph_cache_set_slot_in_flight(&c, 0, v_c0);
  // First overlap attempt defers because bank 1 is not yet created.
  op_c.params[0] = 101;
  assert(qd_graph_cache_encode_slot(&c, 1, &op_c, 1, NULL, err, sizeof err) == 1);
  assert(qd_graph_cache_wait_slot(&c, 0, &gpu_s, err, sizeof err) == 0);
  // Now idle: encoding into slot 1 populates bank 1.
  assert(qd_graph_cache_encode_slot(&c, 1, &op_c, 1, &v_c1, err, sizeof err) == 0);
  assert(v_c1 == v_c0 && v_c0->saved[1] >= 0 && v_c0->saved[1] != v_c0->saved[0]);
  qd_graph_cache_set_slot_in_flight(&c, 1, v_c1);
  // While slot 1 runs bank 1 (param=101), slot 0 encodes bank 0 (param=102) cleanly!
  op_c.params[0] = 102;
  assert(qd_graph_cache_encode_slot(&c, 0, &op_c, 1, &v_c0, err, sizeof err) == 0);
  assert(g_patch_vals[v_c0->saved[1]][0][0] == 101);
  assert(g_patch_vals[v_c0->saved[0]][0][0] == 102);
  assert(qd_graph_cache_wait_slot(&c, 1, &gpu_s, err, sizeof err) == 0);
  // Flip: slot 0 in flight (bank 0 = 102), slot 1 encodes bank 1 (param=103).
  qd_graph_cache_set_slot_in_flight(&c, 0, v_c0);
  op_c.params[0] = 103;
  assert(qd_graph_cache_encode_slot(&c, 1, &op_c, 1, &v_c1, err, sizeof err) == 0);
  assert(g_patch_vals[v_c0->saved[0]][0][0] == 102);
  assert(g_patch_vals[v_c0->saved[1]][0][0] == 103);
  assert(qd_graph_cache_wait_slot(&c, 0, &gpu_s, err, sizeof err) == 0);

  qd_graph_cache_free(&c);
  test_steps(op_a);
  puts("graph_cache_test: ok");
  return 0;
}
