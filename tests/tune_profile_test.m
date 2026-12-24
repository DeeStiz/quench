// Exercise native profile parsing without opening a Metal device.
#import "../src/tune_device.m"
#import "../src/optimization_probe.m"
#include "../src/verify_width.h"
#include <assert.h>

// The child protocol is also checked without launching a model. Fail closed
// on incomplete or non-representative output before comparing plans.
static void checkChildOutput(void) {
  qd_engine_options e = {0};
  qd_candidate plan = {.chunk = 512};
  probe_sample sample;
  json_t *ids = json_array();
  for (unsigned i = 0; i < PROBE_TOKENS; ++i)
    json_array_append_new(ids, json_integer(500 + i));
  json_t *result = json_pack("{s:o,s:[ii],s:i,s:i,s:i,s:s,s:s,s:f,s:f,s:n}",
                             "generated_ids", ids, "thermal", 0, 1, "prompt_ids", 600,
                             "chunk", 512, "mtp_depth", 0, "kv_cache", "bf16",
                             "prefill", "bf16", "first_id_s", .25, "decode_wall_s", .5,
                             "mtp");
  assert(result && sample_read(result, &e, plan, 0, 600, 2048, &sample));
  json_object_set_new(result, "metal_allocated_bytes", json_integer(888));
  json_object_set_new(result, "peak_process_bytes", json_integer(999));
  json_object_set_new(result, "calibration_build", json_string(QUENCH_VERSION "/" QUENCH_GIT_SHA));
  assert(result && !sample_read(result, &e, plan, 0, 600, 2048, &sample));
  assert(sample.total == .75 && sample.ids[PROBE_TOKENS - 1] == 500 + PROBE_TOKENS - 1);
  assert(sample_read(result, &e, plan, 0, 600, 512, &sample));
  assert(sample_read(result, &e, plan, 0, 599, 2048, &sample));
  json_array_set_new(json_object_get(result, "thermal"), 1, json_integer(2));
  assert(sample_read(result, &e, plan, 0, 600, 2048, &sample));
  json_array_set_new(json_object_get(result, "thermal"), 1, json_integer(0));
  json_array_remove(ids, 0);
  assert(sample_read(result, &e, plan, 0, 600, 2048, &sample));
  json_decref(result);
}


int main(void) {
  @autoreleasepool {
    checkChildOutput();
    assert(global_change(QD_ARCH_QWEN4, 2048, 4));
    assert(!global_change(QD_ARCH_QWEN4, 2048, 1024));
    assert(global_change(QD_ARCH_QWEN35, 2048, 1024));
    assert(!global_change(QD_ARCH_QWEN35, 2048, 2048));
    probe_sample ref = {.prefill="bf16", .first=1, .decode=1, .total=2, .peak=100};
    probe_sample trial = {.prefill="bf16", .first=.4, .decode=1.1, .total=1.5, .peak=100};
    assert(longer_win(&ref, &ref, &trial, 1) == 1);
    assert(longer_win(&ref, &ref, &trial, 0) == 0);
    trial.peak = 106;
    assert(longer_win(&ref, &ref, &trial, 1) == 0);
    trial.peak = 100;
    trial.ids[39] = 7;
    assert(longer_win(&ref, NULL, &trial, 1) == 0);
    assert(longer_win(&ref, &ref, &trial, 1) == 0);
    trial.ids[39] = 0;
    assert(longer_win(&ref, NULL, &trial, 1) == 1);
    trial.prefill = "int8";
    assert(longer_win(&ref, &ref, &trial, 1) < 0);
    assert(longer_win(&ref, &ref, &ref, 1) == 0);
    qd_probe_result reads[] = {{1, 1, 0, {9, 9}, {8, 8}, {1, 1}, {1, 1}},
                               {1, 1, 0, {5, 5}, {4, 4}, {1, 1}, {1, 1}},
                               {1, 1, 0, {8, 8}, {7, 7}, {1, 1}, {1, 1}}};
    assert(clear_win(&reads[0], &reads[1]) && !clear_win(&reads[0], &reads[2]));
    reads[1].first_s[1] = 4.1; // both rounds must show it
    assert(!clear_win(&reads[0], &reads[1]));
    // Two M1 Max from issue 51, with 32 and 24 GPU cores. The seconds at 512
    // tokens are reported, those at 64 follow from the lengths each one ran.
    const double m1_32_narrow[] = {1.17, 9.32}, m1_32_wide[] = {6.05, 10.04};
    assert(qd_narrow_below(qd_narrow_lengths, m1_32_narrow, m1_32_wide, 2048) == 589);
    const double m1_24_narrow[] = {1.39, 11.10}, m1_24_wide[] = {8.03, 12.94};
    uint32_t below = qd_narrow_below(qd_narrow_lengths, m1_24_narrow, m1_24_wide, 2048);
    assert(below == 683);
    // That Mac measured 512 and 1,024 tokens too, on either side of the limit.
    const uint32_t longer[] = {512, 1024};
    const double longer_narrow[] = {11.10, 22.30}, longer_wide[] = {12.94, 18.55};
    assert(qd_narrow_below(longer, longer_narrow, longer_wide, 2048) == 680);
    assert(qd_prompt_rows(2048, below, 512) == 4 && qd_prompt_rows(2048, below, 1024) == 1024);
    // A lead that shrinks slowly, not at all or grows ends at the cap.
    const double fours[] = {1, 8}, slowly[] = {3, 9.9}, level[] = {3, 10}, grows[] = {3, 11};
    assert(qd_narrow_below(qd_narrow_lengths, fours, slowly, 2048) == QD_NARROW_MOST);
    assert(qd_narrow_below(qd_narrow_lengths, fours, level, 2048) == QD_NARROW_MOST);
    assert(qd_narrow_below(qd_narrow_lengths, fours, grows, 2048) == QD_NARROW_MOST);
    // Whatever the limit, a full chunk is one step.
    for (uint32_t chunk = 512; chunk <= 2048; chunk *= 2) {
      uint32_t limit = qd_narrow_below(qd_narrow_lengths, fours, level, chunk);
      assert(limit <= chunk && qd_prompt_rows(chunk, limit, chunk) == chunk);
      assert(qd_prompt_rows(chunk, limit, limit - 1) == 4);
    }
    // An M5 on matrix kernels, where the lines cross early. A tie is no reason
    // to switch.
    const double m5_narrow[] = {.3, 2.3}, m5_wide[] = {.5, 1.1};
    assert(qd_narrow_below(qd_narrow_lengths, m5_narrow, m5_wide, 2048) == 128);
    assert(!qd_narrow_below(qd_narrow_lengths, m5_wide, m5_narrow, 2048));
    assert(!qd_narrow_below(qd_narrow_lengths, m5_wide, m5_wide, 2048));
    const double bad[] = {NAN, 1};
    assert(!qd_narrow_below(qd_narrow_lengths, bad, m5_wide, 2048));
    NSDictionary *rows = @{@"key": @"k", @"narrow_s": @[@.3, @2.3], @"wide_s": @[@.5, @1.1]};
    assert(readNarrow(rows, @"k", 2048) == 128 && !readNarrow(rows, @"other", 2048) &&
           !readNarrow(nil, @"k", 2048));
    // Records hold times, not the limit.
    NSDictionary *m1 = @{@"key": @"k", @"narrow_s": @[@1.39, @11.1], @"wide_s": @[@8.03, @12.94]};
    assert(readNarrow(m1, @"k", 2048) == below && readNarrow(m1, @"k", 512) == 512);
    assert(!readNarrow(@{@"key": @"k"}, @"k", 2048)); // no answer on this setup
    assert(!readNarrow(@{@"key": @"k", @"narrow_s": @[@.3], @"wide_s": @[@.5, @1.1]}, @"k", 2048));
    assert(!readNarrow(@{@"key": @"k", @"narrow_s": @[@"x", @2], @"wide_s": @[@.5, @1.1]}, @"k", 2048));
    // An unfinished check keeps the chunk, and plans with the same one stay.
    qd_candidate wide[] = {{2048, 0, QD_VERIFY_FAMILY}, {4, 0, QD_VERIFY_FAMILY}, {2048, 8, QD_VERIFY_FAMILY}};
    assert(!keep_chunk(QD_ARCH_QWEN35, wide, 3, reads));
    assert(reads[0].exercised && !reads[1].exercised && reads[2].exercised);
    NSMutableSet *keys = [NSMutableSet set];
    NSString *fixture = @"src/tuning.h";
    for (NSString *gpu in @[
           @"M5 Max", @"M6", @"M6 Pro", @"M6 Max", @"M6 Ultra", @"M7 Ultra",
           @"Unknown unified GPU"
         ]) {
      NSDictionary *hw =
          @{@"gpu" : gpu,
            @"memory" : @51539607552,
            @"apple10" : @YES};
      NSString *key = keyFor(hw, fixture);
      assert(key && ![keys containsObject:key]);
      assert([key isEqual:keyFor(hw, fixture)]);
      assert(![key isEqual:keyFor(hw, @"src/tuning.c")]);
      assert(![modelKey(key, YES) isEqual:modelKey(key, NO)]);
      [keys addObject:key];
    }
    NSMutableArray *g = [NSMutableArray array];
    for (int i = 0; i < 23; i++)
      [g addObject:@2];
    NSDictionary *p = @{@"groups" : g, @"key" : @"fixture"};
    tune_plan t = {0};
    assert(unpack(p, @"fixture", &t) && t.active);
    assert(!unpack(p, @"stale", &t));
    for (int i = 0; i < 23; i++) {
      g[i] = @3;
      assert(!unpack(p, @"fixture", &t));
      g[i] = @2;
    }
    assert(!qualified(
        @{@"cap" : @8,
          @"trials" : @{@"8" : @{@"exact" : @NO}}},
        @"trials", @"cap", 3, 8));
    qd_probe_result results[] = {
      {1, 1, 0, {1, 1}, {.5,.5}, {.5,.5}, {100,100}},
      {1, 1, 0, {.8,.9}, {.4,.4}, {.4,.5}, {100,100}}};
    qd_engine_options engine = {0};
    qd_candidate plans[] = {{2048, 0, QD_VERIFY_FAMILY}, {1024, 0, QD_VERIFY_FAMILY}};
    NSDictionary *record = planRecord(@"key", results, 2);
    assert(readWinner(record, @"key", &engine, plans, 2) == 1);
    assert(readWinner(record, @"stale", &engine, plans, 2) == -1);
    assert(readWinner(record, @"key", &engine, plans, 1) == -1);
    assert(readWinner(@{@"key": @"key", @"trials": @[@1]}, @"key", &engine, plans, 1) == -1);
    qd_probe_result partial[] = {{0}, results[1]};
    assert(readWinner(planRecord(@"key", partial, 2), @"key", &engine, plans, 2) == 1);
    partial[1].exact = 0;
    assert(readWinner(planRecord(@"key", partial, 2), @"key", &engine, plans, 2) == -1);
    // Four rows read the prompt faster while decoding varies by 10%, as it did
    // between two runs of the same plan. Any other plan must not decode slower.
    qd_probe_result four[] = {{1, 1, 0, {1.255, 1.290}, {.948, .982}, {.307, .308}, {100, 100}},
                              {1, 1, 0, {1.099, 1.142}, {.761, .803}, {.338, .339}, {100, 100}}};
    record = planRecord(@"key", four, 2);
    assert(readWinner(record, @"key", &engine, plans, 2) == 0);
    plans[1].chunk = 4;
    assert(readWinner(record, @"key", &engine, plans, 2) == 1);
    engine.depth = 2;
    assert(readWinner(record, @"key", &engine, plans, 2) == 0);
    engine.depth = 0;
    plans[0].copy_gram = plans[1].copy_gram = 8;
    assert(readWinner(record, @"key", &engine, plans, 2) == 0);
    plans[0].copy_gram = plans[1].copy_gram = 0;
    engine.dflash_dir = "draft";
    assert(readWinner(record, @"key", &engine, plans, 2) == 0);
    engine.dflash_dir = NULL;
    engine.batch_verify = 1;
    assert(readWinner(record, @"key", &engine, plans, 2) == 0);
    engine.batch_verify = 0;
    plans[1].verifier = QD_VERIFY_ROWS_ONLY;
    assert(readWinner(record, @"key", &engine, plans, 2) == 0);
    plans[1].verifier = QD_VERIFY_FAMILY;
    four[1] = four[0]; // a tie keeps the wide chunk
    assert(readWinner(planRecord(@"key", four, 2), @"key", &engine, plans, 2) == 0);
    four[1].first_s[0] = four[1].first_s[1] = 2; // and so do slower prompts
    four[1].total_s[0] = four[1].total_s[1] = 2.3;
    assert(readWinner(planRecord(@"key", four, 2), @"key", &engine, plans, 2) == 0);
    results[1].exact = 0;
    assert(readWinner(planRecord(@"key", results, 2), @"key", &engine, plans, 2) == 0);
    results[1].total_s[0] = NAN;
    assert(!planRecord(@"key", results, 2));
    NSDictionary *late = @{@"key" : @"key", @"tries" : @2};
    assert(searchTries(late, @"key") == SEARCH_TRIES && !searchTries(late, @"stale"));
    assert(!searchTries(nil, @"key") && !searchTries(@{@"key" : @"key", @"tries" : @"2"}, @"key"));
    assert(readWinner(late, @"key", &engine, plans, 2) == -1);
    double late_s = probe_now() - 1, early_s = probe_now() + 60;
    assert(out_of_time(PROBE_TIMEOUT, early_s) == 1 && out_of_time(-1, late_s) == 1);
    assert(out_of_time(-1, early_s) == -1 && out_of_time(-2, late_s) == -1);
    puts("Profile isolation and invalid candidate checks passed");
  }
}
