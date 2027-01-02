// The engine's go/no-go for a GPU (src/hardware_common.c): the verdict the
// stage device enforces and quench check reports.
#include "../src/hardware.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static qd_gpu_support verdict(const qd_hardware *h) {
  qd_gpu_support s;
  qd_hardware_support(h, &s);
  // Every verdict explains itself in one line that was not cut short.
  assert(s.summary[0] && strlen(s.summary) < sizeof s.summary - 1);
  assert(!strchr(s.summary, '\n'));
  int runs = qd_hardware_runs_engine(h);
  assert(runs == (s.status == QD_GPU_UNCHECKED ? -1 : s.status != QD_GPU_UNSUPPORTED));
  if (s.status == QD_GPU_UNSUPPORTED || s.status == QD_GPU_UNCHECKED)
    assert(!s.tuned);
  return s;
}

static int has(const qd_gpu_support *s, const char *text) {
  return strstr(s->summary, text) != NULL;
}

// A Mac as hardware_apple.m would measure it.
static qd_hardware measured(const char *gpu, uint32_t family) {
  qd_hardware h;
  qd_hardware_assume(&h, 48ull << 30);
  snprintf(h.gpu, sizeof h.gpu, "%s", gpu);
  h.apple_family = family;
  h.measured = 1;
  h.metal4 = QD_HW_YES;
  h.os_major = 27, h.os_minor = 2;
  h.max_threads = 1024, h.threadgroup_memory = 32768;
  return h;
}

static void assumed_macs(void) {
  qd_hardware h;
  qd_hardware_assume(&h, 64ull << 30);
  qd_gpu_support s = verdict(&h);
  assert(s.status == QD_GPU_UNCHECKED && !s.generation[0] && has(&s, "family 7")); // no family

  // Before the Metal 4 programming model: refused, naming the capability.
  for (uint32_t family = 1; family < QD_MIN_APPLE_FAMILY; ++family) {
    h.apple_family = family;
    s = verdict(&h);
    assert(s.status == QD_GPU_UNSUPPORTED && has(&s, "not supported: the Metal 4"));
  }
  // M1 to M4: every capability is documented, no output is verified.
  static const char *const older[] = {"M1", "M2", "M3 or M4"};
  for (uint32_t family = 7; family <= 9; ++family) {
    h.apple_family = family;
    s = verdict(&h);
    assert(s.status == QD_GPU_UNVERIFIED && !s.tuned);
    assert(!strcmp(s.generation, older[family - 7]));
    assert(has(&s, ": unverified: on an M1 Max with macOS 27, 0.3.5 gave the right output") == (family == 7));
    assert(has(&s, "Other M1 chips are untested") == (family == 7));
    assert(has(&s, "issues/51)") == (family == 7)); // not cut short
    assert(has(&s, "expected to work, unverified") == (family != 7) && has(&s, older[family - 7]));
    assert(!has(&s, "simulated"));
  }
  // The one verified family.
  h.apple_family = QD_VERIFIED_APPLE_FAMILY;
  s = verdict(&h);
  assert(s.status == QD_GPU_VERIFIED && s.tuned && !strcmp(s.generation, "M5"));
  assert(has(&s, "supported, verified") && !has(&s, "unverified"));
  // Newer families are accepted, with the verified family's defaults, and
  // never called verified.
  h.apple_family = 11;
  s = verdict(&h);
  assert(s.status == QD_GPU_UNVERIFIED && s.tuned && !strcmp(s.generation, "M6"));
  assert(has(&s, "expected to work, unverified") && has(&s, "newer than family 10"));
  for (uint32_t family = QD_NEWEST_KNOWN_APPLE_FAMILY + 1; family <= 64; ++family) {
    h.apple_family = family;
    s = verdict(&h);
    assert(s.status == QD_GPU_UNVERIFIED && s.tuned && !strcmp(s.generation, "future"));
    assert(has(&s, "newer than this build knows") && has(&s, "expected to work, unverified"));
  }
  // An assumed Mac's unknown Metal and macOS capabilities are not held
  // against it, even with the fields at their worst.
  h.apple_family = 10, h.unified = 0, h.max_threads = 1;
  h.os_major = 12, h.metal4 = QD_HW_NO;
  assert(verdict(&h).status == QD_GPU_VERIFIED);
}

static void measured_macs(void) {
  qd_hardware h = measured("Apple M5 Max", 10);
  qd_gpu_support s = verdict(&h);
  assert(s.status == QD_GPU_VERIFIED && s.tuned && !strcmp(s.generation, "M5"));
  assert(has(&s, "Apple GPU family 10 (M5): supported, verified"));

  // The device name tells M3 from M4, which share family 9.
  h = measured("Apple M4 Pro", 9);
  s = verdict(&h);
  assert(s.status == QD_GPU_UNVERIFIED && !s.tuned && !strcmp(s.generation, "M4"));
  h = measured("Apple M3", 9);
  assert(!strcmp(verdict(&h).generation, "M3"));
  h = measured("Apple M12 Ultra", 17);
  s = verdict(&h);
  assert(s.status == QD_GPU_UNVERIFIED && s.tuned && !strcmp(s.generation, "M12"));
  // A name with no M number falls back to the family.
  h = measured("Apple Paravirtual device", 8);
  assert(!strcmp(verdict(&h).generation, "M2"));
  h = measured("Apple M", 7);
  assert(!strcmp(verdict(&h).generation, "M1"));

  // Each missing capability refuses with its own reason.
  h = measured("Apple M4", 9);
  h.os_major = 26, h.os_minor = 1;
  s = verdict(&h);
  assert(s.status == QD_GPU_UNSUPPORTED && has(&s, "macOS 26.2") && has(&s, "runs 26.1"));
  h.os_major = 15, h.os_minor = 6;
  assert(verdict(&h).status == QD_GPU_UNSUPPORTED);
  h.os_major = 26, h.os_minor = 2;
  assert(verdict(&h).status == QD_GPU_UNVERIFIED);
  h.os_major = 28, h.os_minor = 0;
  assert(verdict(&h).status == QD_GPU_UNVERIFIED);
  h.os_major = 0, h.os_minor = 0; // version not read
  assert(verdict(&h).status == QD_GPU_UNVERIFIED);

  h = measured("Apple M5 Max", 10);
  h.metal4 = QD_HW_NO;
  s = verdict(&h);
  assert(s.status == QD_GPU_UNSUPPORTED && has(&s, "MTLGPUFamilyMetal4"));
  h.metal4 = QD_HW_UNKNOWN;
  assert(verdict(&h).status == QD_GPU_VERIFIED);

  h = measured("Apple M5 Max", 10);
  h.unified = 0;
  s = verdict(&h);
  assert(s.status == QD_GPU_UNSUPPORTED && has(&s, "unified memory"));

  h = measured("Apple M5 Max", 10);
  h.max_threads = 512;
  s = verdict(&h);
  assert(s.status == QD_GPU_UNSUPPORTED && has(&s, "1024 threads") && has(&s, "allows 512"));
  h.max_threads = 0; // not read
  assert(verdict(&h).status == QD_GPU_VERIFIED);
  h.max_threads = 4096;
  assert(verdict(&h).status == QD_GPU_VERIFIED);

  // An old family is refused for the family, whatever else it lacks.
  h = measured("Apple A13", 6);
  h.os_major = 15, h.metal4 = QD_HW_NO;
  s = verdict(&h);
  assert(s.status == QD_GPU_UNSUPPORTED && has(&s, "start at family 7"));

  // Measured on an Intel Mac: a Metal GPU of no Apple family.
  memset(&h, 0, sizeof h);
  h.memory = 32ull << 30, h.measured = 1;
  strcpy(h.gpu, "AMD Radeon Pro 5500M");
  s = verdict(&h);
  assert(s.status == QD_GPU_UNSUPPORTED && has(&s, "AMD Radeon Pro 5500M") &&
         has(&s, "not an Apple silicon GPU"));
  h.gpu[0] = 0; // no Metal device at all
  s = verdict(&h);
  assert(s.status == QD_GPU_UNSUPPORTED && has(&s, "No Metal device"));
}

// QUENCH_GPU_FAMILY simulates an older GPU on a measured one, and only that.
static void override(void) {
  qd_hardware h = measured("Apple M5 Max", 10);
  unsetenv("QUENCH_GPU_FAMILY");
  assert(!qd_hardware_apply_override(&h) && h.apple_family == 10 && !h.simulated);

  setenv("QUENCH_GPU_FAMILY", "9", 1);
  assert(qd_hardware_apply_override(&h) && h.apple_family == 9 && h.simulated);
  qd_gpu_support s = verdict(&h);
  // The family decides, not the device's name; the defaults measured on the
  // M5 do not apply.
  assert(s.status == QD_GPU_UNVERIFIED && !s.tuned && !strcmp(s.generation, "M3 or M4"));
  assert(has(&s, "(M3 or M4, simulated)"));

  h = measured("Apple M5 Max", 10);
  setenv("QUENCH_GPU_FAMILY", "6", 1);
  assert(qd_hardware_apply_override(&h));
  s = verdict(&h);
  assert(s.status == QD_GPU_UNSUPPORTED && has(&s, "simulated"));

  // It never raises a family, so it cannot carry a GPU past a refusal.
  static const char *const ignored[] = {"10", "11", "64", "0", "-3", "", "9x", "x", " 9",
                                        "99999999999999999999"};
  for (size_t i = 0; i < sizeof ignored / sizeof *ignored; ++i) {
    h = measured("Apple M5 Max", 10);
    setenv("QUENCH_GPU_FAMILY", ignored[i], 1);
    assert(!qd_hardware_apply_override(&h) && h.apple_family == 10 && !h.simulated);
  }
  h = measured("Apple M1", 7);
  setenv("QUENCH_GPU_FAMILY", "10", 1);
  assert(!qd_hardware_apply_override(&h) && h.apple_family == 7);
  // Not a measured Apple GPU: nothing to lower.
  setenv("QUENCH_GPU_FAMILY", "7", 1);
  qd_hardware_assume(&h, 64ull << 30);
  h.apple_family = 10;
  assert(!qd_hardware_apply_override(&h) && h.apple_family == 10);
  memset(&h, 0, sizeof h);
  h.memory = 32ull << 30, h.measured = 1;
  assert(!qd_hardware_apply_override(&h) && !h.apple_family && !h.simulated);
  unsetenv("QUENCH_GPU_FAMILY");
}

// QUENCH_MACOS simulates an older macOS, and only that.
static void macos_override(void) {
  qd_hardware h = measured("Apple M5 Max", 10);
  h.os_major = 27, h.os_minor = 3;
  setenv("QUENCH_MACOS", "26.2", 1);
  assert(qd_hardware_apply_override(&h) && h.os_major == 26 && h.os_minor == 2);
  // The GPU is still the device's own, and everything measured on it applies
  // but the 8-bit prompt kernels.
  qd_gpu_support s = verdict(&h);
  assert(!h.simulated && s.status == QD_GPU_VERIFIED && s.tuned && s.integer_units &&
         !s.int8_prefill && !strcmp(s.generation, "M5"));
  h.os_major = 27, h.os_minor = 3;
  setenv("QUENCH_MACOS", "26", 1);
  assert(qd_hardware_apply_override(&h) && h.os_major == 26 && !h.os_minor);
  assert(verdict(&h).status == QD_GPU_UNSUPPORTED); // 26.0
  h.os_major = 27, h.os_minor = 3;
  setenv("QUENCH_MACOS", "27.2", 1);
  assert(qd_hardware_apply_override(&h) && h.os_major == 27 && h.os_minor == 2);
  static const char *const ignored[] = {"27.3", "27.4", "28", "28.0", "0",  "-1",   "",
                                        "26.",  "26.x", "x",  " 26",  ".2", "26.2.1"};
  for (size_t i = 0; i < sizeof ignored / sizeof *ignored; ++i) {
    h.os_major = 27, h.os_minor = 3;
    setenv("QUENCH_MACOS", ignored[i], 1);
    assert(!qd_hardware_apply_override(&h) && h.os_major == 27 && h.os_minor == 3);
  }
  setenv("QUENCH_MACOS", "26.2", 1);
  h.os_major = h.os_minor = 0; // version not read
  assert(!qd_hardware_apply_override(&h) && !h.os_major);
  // Both at once.
  h.os_major = 27, h.os_minor = 3;
  setenv("QUENCH_GPU_FAMILY", "9", 1);
  assert(qd_hardware_apply_override(&h) && h.os_major == 26 && h.apple_family == 9);
  s = verdict(&h);
  assert(!s.tuned && !s.integer_units && !s.int8_prefill);
  unsetenv("QUENCH_GPU_FAMILY");
  unsetenv("QUENCH_MACOS");
}

// Other apps' memory lowers what a model may use.
static void beside_other_apps(void) {
  const uint64_t gib = 1ull << 30;
  qd_hardware h = {.memory = 48 * gib, .working_set = 37 * gib, .measured = 1};
  qd_hardware_beside(&h, 0); // unknown
  assert(h.working_set == 37 * gib);
  qd_hardware_beside(&h, 4 * gib);
  assert(h.working_set == 37 * gib);
  qd_hardware_beside(&h, 14 * gib);
  assert(h.working_set == 28 * gib);
  qd_hardware_beside(&h, 60 * gib); // nothing left, which is not the same as unknown
  assert(qd_hardware_gpu_limit(&h) == 1);

  // Synthetic limits. Use the measured working set even on a large Mac.
  h = (qd_hardware){.memory = 128 * gib, .working_set = 91 * gib, .measured = 1};
  qd_hardware_beside(&h, 12 * gib);
  assert(qd_hardware_gpu_limit(&h) == 91 * gib);
  qd_hardware_beside(&h, 32 * gib);
  assert(qd_hardware_gpu_limit(&h) == 80 * gib);
  h = (qd_hardware){.memory = 16 * gib, .working_set = 10 * gib, .measured = 1};
  qd_hardware_beside(&h, 8 * gib);
  assert(qd_hardware_gpu_limit(&h) == 6 * gib);
}

// QUENCH_GPU_CORES lowers a measured Apple GPU's core count without changing
// its family or setting simulated, and never raises it.
static void cores_override(void) {
  qd_hardware h = measured("Apple M5 Max", 10);
  h.gpu_cores = 40;
  unsetenv("QUENCH_GPU_CORES");
  assert(!qd_hardware_apply_override(&h) && h.gpu_cores == 40 && !h.simulated);
  assert(qd_hardware_is_reference_m5_max(&h));

  setenv("QUENCH_GPU_CORES", "10", 1);
  assert(qd_hardware_apply_override(&h) && h.gpu_cores == 10 && !h.simulated);
  assert(!qd_hardware_is_reference_m5_max(&h));

  static const char *const ignored[] = {"40", "80", "0", "-4", "", "10x", " 10"};
  for (size_t i = 0; i < sizeof ignored / sizeof *ignored; ++i) {
    h = measured("Apple M5 Max", 10);
    h.gpu_cores = 40;
    setenv("QUENCH_GPU_CORES", ignored[i], 1);
    assert(!qd_hardware_apply_override(&h) && h.gpu_cores == 40);
  }
  h = measured("Apple M5 Max", 10);
  h.gpu_cores = 0; // core count unknown
  setenv("QUENCH_GPU_CORES", "10", 1);
  assert(!qd_hardware_apply_override(&h) && h.gpu_cores == 0);
  unsetenv("QUENCH_GPU_CORES");
}

static void core_scaling(void) {
  // Reference 40-core M5 Max and unknown (0) return base budgets verbatim.
  assert(qd_hardware_scale_parts(64, 8, 128, 0) == 64);
  assert(qd_hardware_scale_parts(64, 8, 128, 40) == 64);
  assert(qd_hardware_scale_parts_pow2(64, 8, 128, 0) == 64);
  assert(qd_hardware_scale_parts_pow2(64, 8, 128, 40) == 64);
  assert(qd_hardware_scale_parts_pow2(128, 8, 256, 40) == 128);
  assert(qd_hardware_scale_parts_pow2(16, 4, 32, 40) == 16);

  // Base (8-10), Pro (16-20), Max (32-40), Ultra (60-80) tiers.
  assert(qd_hardware_scale_parts_pow2(64, 8, 128, 8) == 16);
  assert(qd_hardware_scale_parts_pow2(64, 8, 128, 10) == 16);
  assert(qd_hardware_scale_parts_pow2(64, 8, 128, 16) == 32);
  assert(qd_hardware_scale_parts_pow2(64, 8, 128, 20) == 32);
  assert(qd_hardware_scale_parts_pow2(64, 8, 128, 32) == 64);
  assert(qd_hardware_scale_parts_pow2(64, 8, 128, 60) == 128);
  assert(qd_hardware_scale_parts_pow2(64, 8, 128, 80) == 128);

  assert(qd_hardware_scale_parts_pow2(128, 8, 256, 10) == 32);
  assert(qd_hardware_scale_parts_pow2(128, 8, 256, 20) == 64);
  assert(qd_hardware_scale_parts_pow2(128, 8, 256, 80) == 256);

  assert(qd_hardware_scale_parts_pow2(16, 4, 32, 10) == 4);
  assert(qd_hardware_scale_parts_pow2(16, 4, 32, 20) == 8);
  assert(qd_hardware_scale_parts_pow2(16, 4, 32, 80) == 32);

  // Low-core pre-M5 GPUs cap default prompt chunk to 512.
  qd_hardware m4_base = measured("Apple M4", 9);
  m4_base.gpu_cores = 10;
  assert(qd_hardware_default_chunk(2048, &m4_base) == 512);
  assert(qd_hardware_default_chunk(1024, &m4_base) == 512);
  assert(qd_hardware_default_chunk(256, &m4_base) == 256);
  // Pro/Max pre-M5, any M5+, or unknown core count keep the family default.
  qd_hardware m4_pro = measured("Apple M4 Pro", 9);
  m4_pro.gpu_cores = 20;
  assert(qd_hardware_default_chunk(2048, &m4_pro) == 2048);
  qd_hardware m5_base = measured("Apple M5", 10);
  m5_base.gpu_cores = 10;
  assert(qd_hardware_default_chunk(2048, &m5_base) == 2048);
  assert(!qd_hardware_is_reference_m5_max(&m5_base));
  qd_hardware assumed;
  qd_hardware_assume(&assumed, 16ull << 30);
  assumed.apple_family = 7;
  assert(qd_hardware_default_chunk(2048, &assumed) == 2048);
  assert(!qd_hardware_is_reference_m5_max(&assumed));
}

int main(void) {
  beside_other_apps();
  assert(QD_MIN_APPLE_FAMILY <= QD_VERIFIED_APPLE_FAMILY &&
         QD_VERIFIED_APPLE_FAMILY <= QD_NEWEST_KNOWN_APPLE_FAMILY);
  assert(!strcmp(qd_gpu_status_name(QD_GPU_VERIFIED), "supported"));
  assert(!strcmp(qd_gpu_status_name(QD_GPU_UNVERIFIED), "unverified"));
  assert(!strcmp(qd_gpu_status_name(QD_GPU_UNSUPPORTED), "unsupported"));
  assert(!strcmp(qd_gpu_status_name(QD_GPU_UNCHECKED), "unchecked"));
  assumed_macs();
  measured_macs();
  override();
  macos_override();
  cores_override();
  core_scaling();
  puts("hardware verdicts: ok");
  return 0;
}
