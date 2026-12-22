#include "chat_guard.h"

#include <stdlib.h>
#include <string.h>

enum { STOPS = 8 };

struct qc_guard {
  qd_constraint constraint;
  qg_grammar *grammar;
  const qg_vocab *vocab;
  qg_run *run;
  qg_state kept;  // after the reply so far
  qg_state tried; // after the IDs the engine tried since
  qg_state next;
  uint32_t *allowed, words;
  uint32_t stops[STOPS], stop_count;
  int broken;
};

static int advance(qc_guard *g, qg_state *state, uint32_t id) {
  if (!qg_accept(g->run, g->vocab, state, id, &g->next))
    return 0;
  qg_state old = *state;
  *state = g->next;
  g->next = old;
  return 1;
}

static int over(const qc_guard *g) { return g->broken || qg_complete(&g->tried); }

static int accept(void *context, uint32_t id) {
  qc_guard *g = context;
  if (!over(g))
    return advance(g, &g->tried, id);
  for (uint32_t i = 0; i < g->stop_count; ++i)
    if (g->stops[i] == id)
      return 1;
  return 0;
}

static int any(const uint32_t *allowed, uint32_t vocab) {
  for (uint32_t i = 0; i < vocab / 32; ++i)
    if (allowed[i])
      return 1;
  return vocab % 32 && allowed[vocab / 32] << (32 - vocab % 32);
}

static const uint32_t *mask(void *context, uint32_t vocab) {
  qc_guard *g = context;
  // A row of logits may be longer than the tokenizer's list, or shorter.
  uint32_t ids = qg_vocab_ids(g->vocab), words = ((vocab > ids ? vocab : ids) + 31) / 32;
  if (words > g->words) {
    uint32_t *more = realloc(g->allowed, words * sizeof *more);
    if (!more)
      return NULL;
    g->allowed = more;
    g->words = words;
  }
  memset(g->allowed, 0, g->words * sizeof *g->allowed);
  if (!over(g)) {
    qg_mask(g->run, g->vocab, &g->tried, g->allowed);
    g->broken = qg_failed(g->run) || !any(g->allowed, vocab);
  }
  if (over(g)) {
    memset(g->allowed, 0, g->words * sizeof *g->allowed);
    for (uint32_t i = 0; i < g->stop_count; ++i)
      if (g->stops[i] < vocab)
        g->allowed[g->stops[i] >> 5] |= 1u << (g->stops[i] & 31);
  }
  return g->allowed;
}

qc_guard *qc_guard_new(qg_grammar *grammar, const qg_vocab *v, const uint32_t *stops,
                       uint32_t stop_count) {
  qc_guard *g = grammar && v && stop_count <= STOPS ? calloc(1, sizeof *g) : NULL;
  if (!g) {
    qg_free(grammar);
    return NULL;
  }
  g->constraint = (qd_constraint){g, accept, mask};
  g->grammar = grammar;
  g->vocab = v;
  g->stop_count = stop_count;
  if (stop_count)
    memcpy(g->stops, stops, stop_count * sizeof *stops);
  if ((g->run = qg_run_new(grammar))) {
    qg_start(g->run, &g->kept);
    if (!qg_failed(g->run) && !qg_state_copy(&g->tried, &g->kept))
      return g;
  }
  qc_guard_free(g);
  return NULL;
}

void qc_guard_free(qc_guard *g) {
  if (!g)
    return;
  qg_state_free(&g->kept);
  qg_state_free(&g->tried);
  qg_state_free(&g->next);
  qg_run_free(g->run);
  qg_free(g->grammar);
  free(g->allowed);
  free(g);
}

const qd_constraint *qc_guard_constraint(const qc_guard *g) { return g ? &g->constraint : NULL; }

void qc_guard_commit(qc_guard *g, const uint32_t *ids, uint32_t count) {
  if (!g || g->broken)
    return;
  for (uint32_t i = 0; i < count && !g->broken; ++i)
    g->broken = !advance(g, &g->kept, ids[i]);
  if (qg_state_copy(&g->tried, &g->kept) || qg_failed(g->run))
    g->broken = 1;
}

int qc_guard_broken(const qc_guard *g) { return g && g->broken; }
