// Which file bytes a weight binder maps, shared by the binder
// (src/checkpoint_bind.c) and the memory planner (src/model_plan.c) so the
// plan is the binder's own rule. Pure C, no Metal.
#ifndef QUENCH_BIND_LAYOUT_H
#define QUENCH_BIND_LAYOUT_H

#include <stdint.h>

// One tensor, in file order (by file, then offset).
typedef struct {
  uint64_t offset, bytes; // absolute file offset and payload size
  uint32_t file;          // records of different files never share a span
  uint8_t zero_copy;      // read in place from a span; else copied
} qd_bind_record;

// One file mapping: bytes [start, end) of records[first].file. Its records
// are [first, first + count); a copied record inside it is a hole the span
// also covers.
typedef struct {
  uint64_t start, end;
  uint32_t first, count;
} qd_bind_span;

enum {
  // A span covers its whole group of contiguous tensors, copies included,
  // once any of them is read in place (the DFlash2 and DSpark loaders).
  QD_BIND_WHOLE_GROUP = 0,
  // A span holds only tensors read in place. Copies at a group's ends are
  // left out, and a run of copies inside it splits the span when that frees
  // at least one whole page (checkpoint_bind.c).
  QD_BIND_SPLIT_COPIES = 1,
};

// Groups contiguous records of one file, each at most 1 GiB from the page
// that holds its first byte, then lays out its spans by mode. spans needs
// room for count entries (there is at most one per record). Returns the
// number of spans.
uint32_t qd_bind_layout(const qd_bind_record *records, uint32_t count, uint64_t page,
                        int mode, qd_bind_span *spans);

// Bytes of record r that the span's pages cover (0 when r lies outside).
uint64_t qd_bind_overlap(const qd_bind_record *r, const qd_bind_span *span,
                         const qd_bind_record *records, uint64_t page);

#endif
