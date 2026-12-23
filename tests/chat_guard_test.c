// The guard between a reply's grammar and an engine, with a small vocabulary:
// IDs 0 to 255 are bytes, then a marker, a stop ID and a few longer tokens.
#include "../src/chat_guard.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

enum { CLOSE = 256, STOP, OTHER_STOP, TRUE, TRUE_AND, IDS };
static const char *const k_words[] = {"</think>", "<stop>", "<other>", "true", "true,"};

static const uint8_t *bytes(void *context, uint32_t id, size_t *len, int *special) {
  static uint8_t single[256];
  (void)context;
  *special = id >= CLOSE && id <= OTHER_STOP;
  if (id < 256) {
    single[id] = (uint8_t)id;
    *len = 1;
    return &single[id];
  }
  *len = strlen(k_words[id - 256]);
  return (const uint8_t *)k_words[id - 256];
}

static int allows(const qd_constraint *c, uint32_t vocab, uint32_t id) {
  const uint32_t *m = c->mask(c->context, vocab);
  assert(m);
  return m[id >> 5] >> (id & 31) & 1;
}

static uint32_t allowed_count(const qd_constraint *c, uint32_t vocab) {
  const uint32_t *m = c->mask(c->context, vocab);
  uint32_t n = 0;
  assert(m);
  for (uint32_t id = 0; id < vocab; ++id)
    n += m[id >> 5] >> (id & 31) & 1;
  return n;
}

// Reasoning, </think>, then "[true]" or "[true,true]" and the stop ID.
static qg_grammar *reply(void) {
  static const uint32_t barred[] = {CLOSE, STOP, OTHER_STOP};
  qg_grammar *g = qg_new();
  char error[200];
  assert(g);
  uint32_t end = qg_token(g, STOP, QG_END);
  uint32_t two = qg_text(g, ",true]", 6, end), one = qg_text(g, "]", 1, end);
  uint32_t body = qg_text(g, "[true", 5, qg_or(g, one, two));
  uint32_t start = qg_free_tokens(g, barred, 3, qg_token(g, CLOSE, body));
  uint32_t rule = qg_rule(g);
  qg_define(g, rule, start);
  assert(!qg_finish(g, rule, error, sizeof error));
  return g;
}

int main(void) {
  static const uint32_t stops[] = {STOP, OTHER_STOP};
  qg_vocab *v = qg_vocab_new(IDS, bytes, NULL);
  assert(v && qg_vocab_ids(v) == IDS);
  assert(!qc_guard_constraint(NULL) && !qc_guard_broken(NULL));
  qc_guard_commit(NULL, stops, 1);

  qc_guard *g = qc_guard_new(reply(), v, stops, 2);
  const qd_constraint *c = qc_guard_constraint(g);
  assert(g && c);
  // Reasoning is free but for the stop IDs, whatever the row's length.
  assert(allowed_count(c, IDS) == IDS - 2 && !allows(c, IDS, STOP));
  assert(allowed_count(c, 100) == 100 && allowed_count(c, 4096) == IDS - 2);
  assert(!c->accept(c->context, STOP) && c->accept(c->context, 'x'));
  // What an engine tries counts only once it is part of the reply.
  assert(c->accept(c->context, CLOSE) && !c->accept(c->context, 'x'));
  assert(allowed_count(c, IDS) == 1 && allows(c, IDS, '['));
  qc_guard_commit(g, (const uint32_t[]){'x'}, 1);
  assert(c->accept(c->context, 'y'));
  // The server may close the reasoning in the last ID's place.
  qc_guard_commit(g, (const uint32_t[]){CLOSE}, 1);
  assert(!c->accept(c->context, 'y') && c->accept(c->context, '['));
  // Tokens may span what the grammar spells byte by byte.
  assert(allows(c, IDS, TRUE) && allows(c, IDS, TRUE_AND) && allows(c, IDS, 't'));
  assert(allowed_count(c, IDS) == 3);
  assert(c->accept(c->context, TRUE_AND) && c->accept(c->context, TRUE));
  assert(!c->accept(c->context, ',') && !c->accept(c->context, STOP));
  assert(c->accept(c->context, ']') && c->accept(c->context, STOP));
  // Nothing but a stop ID follows a complete reply, and that breaks nothing.
  assert(!c->accept(c->context, 'x') && c->accept(c->context, OTHER_STOP));
  assert(allowed_count(c, IDS) == 2 && allows(c, IDS, STOP));
  qc_guard_commit(g, (const uint32_t[]){'[', TRUE_AND, TRUE, ']', STOP}, 5);
  assert(!qc_guard_broken(g));
  qc_guard_free(g);

  // An ID that may not stand there ends the reply, once.
  g = qc_guard_new(reply(), v, stops, 2);
  c = qc_guard_constraint(g);
  qc_guard_commit(g, (const uint32_t[]){CLOSE, 'x', '['}, 3);
  assert(qc_guard_broken(g) && !c->accept(c->context, '['));
  assert(c->accept(c->context, STOP) && allowed_count(c, IDS) == 2);
  qc_guard_commit(g, stops, 1);
  assert(qc_guard_broken(g));
  qc_guard_free(g);

  // So does a row that leaves out every ID that could follow.
  g = qc_guard_new(reply(), v, stops, 2);
  c = qc_guard_constraint(g);
  qc_guard_commit(g, (const uint32_t[]){CLOSE, '['}, 2);
  assert(allowed_count(c, 't' + 1) == 1 && !qc_guard_broken(g));
  assert(allowed_count(c, 't') == 0 && qc_guard_broken(g));
  assert(allows(c, IDS, STOP));
  qc_guard_free(g);

  assert(!qc_guard_new(NULL, v, stops, 2) && !qc_guard_new(reply(), NULL, stops, 2));
  qg_vocab_free(v);
  puts("reply guard: tried and kept IDs, replaced ones, ends and dead ends passed");
}
