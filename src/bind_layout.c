// See bind_layout.h.
#include "bind_layout.h"

static const uint64_t k_span_limit = 1ull << 30;

static uint64_t page_down(uint64_t x, uint64_t page) { return x / page * page; }
static uint64_t page_up(uint64_t x, uint64_t page) { return (x + page - 1) / page * page; }

static void emit(const qd_bind_record *t, uint32_t first, uint32_t last, qd_bind_span *spans,
                 uint32_t *n) {
  spans[(*n)++] = (qd_bind_span){t[first].offset, t[last].offset + t[last].bytes, first,
                                 last - first + 1};
}

// Spans of the group [first, end).
static void group_spans(const qd_bind_record *t, uint32_t first, uint32_t end, uint64_t page,
                        int mode, qd_bind_span *spans, uint32_t *n) {
  if (mode == QD_BIND_WHOLE_GROUP) {
    for (uint32_t i = first; i < end; ++i)
      if (t[i].zero_copy) {
        emit(t, first, end - 1, spans, n);
        return;
      }
    return;
  }
  // run: first record of the open span; last: its last record read in place.
  uint32_t run = UINT32_MAX, last = 0;
  for (uint32_t i = first; i < end; ++i) {
    if (!t[i].zero_copy)
      continue;
    if (run != UINT32_MAX && last + 1 < i) {
      // Copies [last + 1, i) between two in-place tensors. Ending the span at
      // the hole and starting another after it frees the pages in between;
      // when there are none, a split only adds a buffer.
      uint64_t hole = t[last].offset + t[last].bytes, resume = t[i].offset;
      if (page_down(resume, page) > page_up(hole, page)) {
        emit(t, run, last, spans, n);
        run = UINT32_MAX;
      }
    }
    if (run == UINT32_MAX)
      run = i;
    last = i;
  }
  if (run != UINT32_MAX)
    emit(t, run, last, spans, n);
}

uint32_t qd_bind_layout(const qd_bind_record *t, uint32_t count, uint64_t page, int mode,
                        qd_bind_span *spans) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < count;) {
    uint32_t first = i;
    uint64_t start = t[i].offset, end = start + t[i].bytes;
    for (++i; i < count && t[i].file == t[first].file; ++i) {
      if (t[i].offset != end || t[i].offset + t[i].bytes - page_down(start, page) > k_span_limit)
        break;
      end = t[i].offset + t[i].bytes;
    }
    group_spans(t, first, i, page, mode, spans, &n);
  }
  return n;
}

uint64_t qd_bind_overlap(const qd_bind_record *r, const qd_bind_span *span,
                         const qd_bind_record *records, uint64_t page) {
  if (r->file != records[span->first].file)
    return 0;
  uint64_t lo = page_down(span->start, page), hi = page_up(span->end, page);
  uint64_t a = r->offset > lo ? r->offset : lo;
  uint64_t b = r->offset + r->bytes < hi ? r->offset + r->bytes : hi;
  return b > a ? b - a : 0;
}
