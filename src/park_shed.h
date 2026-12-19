// Memory-pressure shedding policy for host-parked conversations, shared by
// every adapter with parking (docs/server.md#memory-pressure). Header only
// and dependency free, so park stores and their unit tests need no new
// objects.
//
// A family lists its parked conversations (never the live one, which is in
// device buffers and may be in flight) with their host bytes and recency,
// asks qd_shed_select which to drop, and frees those. A warning drops the
// least recent conversations until at most half of the parked bytes remain
// (at least one conversation); a critical level drops them all.
#ifndef QUENCH_PARK_SHED_H
#define QUENCH_PARK_SHED_H

#include <stdint.h>

enum {
  QD_SHED_NONE = 0,
  QD_SHED_WARN = 1,
  QD_SHED_CRITICAL = 2,
};

typedef struct {
  uint64_t bytes; // host bytes the entry holds
  uint64_t tick;  // larger is more recent
} qd_shed_entry;

static inline const char *qd_shed_name(int level) {
  return level >= QD_SHED_CRITICAL ? "critical" : level == QD_SHED_WARN ? "warning" : "normal";
}

// Writes to drop[] the indexes of the entries to free, least recent first,
// and returns how many. drop must hold count entries. Ties in tick keep
// index order (earlier first).
static inline uint32_t qd_shed_select(int level, const qd_shed_entry *entries,
                                      uint32_t count, uint32_t *drop) {
  if (level <= QD_SHED_NONE || !count)
    return 0;
  uint64_t total = 0;
  for (uint32_t i = 0; i < count; ++i) {
    drop[i] = i;
    total += entries[i].bytes;
  }
  // Insertion sort by recency: a store holds at most a few dozen entries.
  for (uint32_t i = 1; i < count; ++i) {
    uint32_t v = drop[i], j = i;
    while (j && entries[drop[j - 1]].tick > entries[v].tick) {
      drop[j] = drop[j - 1];
      --j;
    }
    drop[j] = v;
  }
  if (level >= QD_SHED_CRITICAL)
    return count;
  uint64_t left = total, keep = total / 2;
  uint32_t n = 0;
  while (n < count && (!n || left > keep))
    left -= entries[drop[n++]].bytes;
  return n;
}

#endif
