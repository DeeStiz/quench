// Holds a reply to its grammar while an engine picks the IDs: the other end of
// qd_constraint (src/engine.h).
#ifndef QUENCH_CHAT_GUARD_H
#define QUENCH_CHAT_GUARD_H

#include "engine.h"
#include "grammar.h"

typedef struct qc_guard qc_guard;

// The grammar covers a whole reply, the stop ID that ends it included. The
// guard owns it from here on, also when it returns NULL for lack of memory. v
// must outlive the guard.
qc_guard *qc_guard_new(qg_grammar *g, const qg_vocab *v, const uint32_t *stops,
                       uint32_t stop_count);
void qc_guard_free(qc_guard *g);
const qd_constraint *qc_guard_constraint(const qc_guard *g); // NULL for NULL

// The IDs that became part of the reply. An engine tries IDs ahead of that, and
// whoever receives them may put another ID in the last one's place.
void qc_guard_commit(qc_guard *g, const uint32_t *ids, uint32_t count);

// Nothing could follow, or an ID that was not allowed became part of the
// reply. From then on the engine is only offered the stop IDs, so that it ends
// the reply as usual and stays fit for the next request.
int qc_guard_broken(const qc_guard *g);

#endif
