#include "hardware.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t working_set_estimate(uint64_t memory) {
  return memory < (36ull << 30) ? memory / 3 * 2 : memory / 4 * 3;
}

void qd_hardware_assume(qd_hardware *h, uint64_t memory) {
  memset(h, 0, sizeof *h);
  h->memory = memory;
  h->working_set = working_set_estimate(memory);
  h->max_buffer = memory / 2;
  h->unified = 1;
}

uint64_t qd_hardware_gpu_limit(const qd_hardware *h) {
  return h->working_set ? h->working_set : working_set_estimate(h->memory);
}

void qd_hardware_beside(qd_hardware *h, uint64_t elsewhere) {
  uint64_t limit = qd_hardware_gpu_limit(h), usable = h->memory - h->memory / 8;
  if (!elsewhere)
    return;
  uint64_t left = usable > elsewhere ? usable - elsewhere : 1; // 0 would mean unknown
  h->working_set = left < limit ? left : limit;
}

// Digits only: strtoul would take a sign or spaces.
static int digits(const char **text, unsigned long *out) {
  if (**text < '0' || **text > '9')
    return -1;
  char *end;
  *out = strtoul(*text, &end, 10);
  *text = end;
  return 0;
}

static int lower_family(qd_hardware *h) {
  const char *value = getenv("QUENCH_GPU_FAMILY");
  unsigned long family;
  if (!value || digits(&value, &family) || *value || !family || family >= h->apple_family)
    return 0;
  h->apple_family = (uint32_t)family;
  h->simulated = 1;
  return 1;
}

static int lower_macos(qd_hardware *h) {
  const char *value = getenv("QUENCH_MACOS");
  unsigned long major, minor = 0;
  if (!value || !h->os_major || digits(&value, &major) || !major)
    return 0;
  if (*value == '.' && (++value, digits(&value, &minor)))
    return 0;
  if (*value || major > h->os_major || (major == h->os_major && minor >= h->os_minor))
    return 0;
  h->os_major = (uint16_t)major;
  h->os_minor = (uint16_t)(minor < UINT16_MAX ? minor : UINT16_MAX);
  return 1;
}

static int lower_cores(qd_hardware *h) {
  const char *value = getenv("QUENCH_GPU_CORES");
  unsigned long cores;
  if (!value || !h->gpu_cores || digits(&value, &cores) || *value || !cores ||
      cores >= h->gpu_cores)
    return 0;
  h->gpu_cores = (uint32_t)cores;
  return 1;
}

int qd_hardware_apply_override(qd_hardware *h) {
  if (!h->measured || !h->apple_family)
    return 0;
  int family = lower_family(h);
  int macos = lower_macos(h);
  int cores = lower_cores(h);
  return family || macos || cores;
}

// The M-series generation of an Apple GPU family (Apple's Metal feature set
// tables, October 23, 2026), "future" past the newest one they name.
static const char *family_generation(uint32_t family) {
  switch (family) {
  case 7: return "M1";
  case 8: return "M2";
  case 9: return "M3 or M4";
  case 10: return "M5";
  case 11: return "M6";
  }
  return family > QD_NEWEST_KNOWN_APPLE_FAMILY ? "future" : "";
}

// "M5" from a device name such as "Apple M5 Max"; 0 when it names no M chip.
static int named_generation(const char *gpu, char *out, size_t size) {
  for (const char *p = strstr(gpu, "Apple M"); p; p = strstr(p + 1, "Apple M")) {
    const char *digits = p + 7;
    size_t n = strspn(digits, "0123456789");
    if (n && n + 2 <= size) {
      snprintf(out, size, "M%.*s", (int)n, digits);
      return 1;
    }
  }
  return 0;
}

static void say(qd_gpu_support *out, const char *format, ...)
    __attribute__((format(printf, 2, 3)));
static void say(qd_gpu_support *out, const char *format, ...) {
  va_list args;
  va_start(args, format);
  vsnprintf(out->summary, sizeof out->summary, format, args);
  va_end(args);
}

void qd_hardware_support(const qd_hardware *h, qd_gpu_support *out) {
  memset(out, 0, sizeof *out);
  uint32_t family = h->apple_family;
  if (!family) {
    if (!h->measured) {
      out->status = QD_GPU_UNCHECKED;
      say(out, "GPU not checked: no GPU family given (the engine needs Apple GPU family %u, "
               "M1, or newer)", QD_MIN_APPLE_FAMILY);
      return;
    }
    // A GPU read from this machine with no Apple family (an Intel or AMD
    // GPU), or no Metal device at all.
    out->status = QD_GPU_UNSUPPORTED;
    if (h->gpu[0])
      say(out, "%s: not supported: it is not an Apple silicon GPU; the engine needs Apple GPU "
               "family %u (M1) or newer", h->gpu, QD_MIN_APPLE_FAMILY);
    else
      say(out, "No Metal device: not supported: the engine needs an Apple silicon GPU, family "
               "%u (M1) or newer", QD_MIN_APPLE_FAMILY);
    return;
  }
  // The device's own name is the better witness (family 9 is both M3 and
  // M4), unless the family is not the device's.
  if (!h->measured || h->simulated ||
      !named_generation(h->gpu, out->generation, sizeof out->generation))
    snprintf(out->generation, sizeof out->generation, "%s", family_generation(family));
  char label[96];
  const char *generation = out->generation;
  if (!strcmp(generation, "future"))
    generation = "newer than this build knows";
  if (*generation)
    snprintf(label, sizeof label, "Apple GPU family %u (%s%s)", family, generation,
             h->simulated ? ", simulated" : "");
  else
    snprintf(label, sizeof label, "Apple GPU family %u%s", family,
             h->simulated ? " (simulated)" : "");

  out->status = QD_GPU_UNSUPPORTED;
  if (family < QD_MIN_APPLE_FAMILY) {
    say(out, "%s: not supported: the Metal 4 programming model and its tensor operations start "
             "at family %u (M1)", label, QD_MIN_APPLE_FAMILY);
    return;
  }
  // What only a measurement can tell. An assumed Mac leaves these unknown.
  if (h->measured) {
    if (h->os_major && (h->os_major < QD_MIN_MACOS_MAJOR ||
                        (h->os_major == QD_MIN_MACOS_MAJOR && h->os_minor < QD_MIN_MACOS_MINOR))) {
      say(out, "%s: not supported: the Metal 4 shader library needs macOS %d.%d or newer; this "
               "Mac runs %u.%u", label, QD_MIN_MACOS_MAJOR, QD_MIN_MACOS_MINOR,
          (unsigned)h->os_major, (unsigned)h->os_minor);
      return;
    }
    if (h->metal4 == QD_HW_NO) {
      say(out, "%s: not supported: the GPU does not report the Metal 4 feature set "
               "(MTLGPUFamilyMetal4)", label);
      return;
    }
    if (!h->unified) {
      say(out, "%s: not supported: the engine shares its buffers between CPU and GPU and needs "
               "unified memory", label);
      return;
    }
    if (h->max_threads && h->max_threads < QD_KERNEL_MAX_THREADS) {
      say(out, "%s: not supported: kernels use thread groups of %d threads; this GPU allows %u",
          label, QD_KERNEL_MAX_THREADS, h->max_threads);
      return;
    }
  }
  out->tuned = out->integer_units = family >= QD_VERIFIED_APPLE_FAMILY;
  out->int8_prefill =
      out->integer_units && (!h->os_major || h->os_major >= QD_INT8_MACOS_MAJOR);
  if (family == QD_VERIFIED_APPLE_FAMILY) {
    out->status = QD_GPU_VERIFIED;
    say(out, "%s: supported, verified on an M5 Max", label);
    return;
  }
  out->status = QD_GPU_UNVERIFIED;
  if (family == 7)
    say(out, "%s: unverified: on an M1 Max with macOS 27, 0.3.5 gave the right output at every "
             "prompt chunk tested. Other M1 chips are untested. Please "
             "report yours (https://github.com/DeeStiz/quench/issues/51)", label);
  else if (family < QD_VERIFIED_APPLE_FAMILY)
    say(out, "%s: expected to work, unverified: Apple documents every Metal feature the engine "
             "uses from family %u (M1), but its output has only been verified on family %u (an M5 "
             "Max)", label, QD_MIN_APPLE_FAMILY, QD_VERIFIED_APPLE_FAMILY);
  else
    say(out, "%s: expected to work, unverified: it is newer than family %u (an M5 Max), the "
             "only one whose output has been verified", label, QD_VERIFIED_APPLE_FAMILY);
}

const char *qd_gpu_status_name(qd_gpu_status status) {
  switch (status) {
  case QD_GPU_VERIFIED: return "supported";
  case QD_GPU_UNVERIFIED: return "unverified";
  case QD_GPU_UNSUPPORTED: return "unsupported";
  case QD_GPU_UNCHECKED: break;
  }
  return "unchecked";
}

int qd_hardware_runs_engine(const qd_hardware *h) {
  qd_gpu_support support;
  qd_hardware_support(h, &support);
  return support.status == QD_GPU_UNCHECKED ? -1 : support.status != QD_GPU_UNSUPPORTED;
}
