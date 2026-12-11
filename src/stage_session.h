// A stage session: one shared Metal 4 stage device (src/stage_device.m) that
// several components of one process borrow, such as the ACE-Music language
// model (Qwen3.5 adapter), the DiT and the audio decoder.
//
// The stage device is process-wide, so at most one session exists at a time,
// and while it is open no component may open the device for itself
// (qd_engine_open refuses; use qd_engine_open_in_session). The host opens the
// session with a metallib that links every component's kernels
// (build/stages.metallib), opens the components on it, and closes it after
// the last of them; qd_stage_session_close refuses while any still borrow it.
//
// Sharing contract for components:
//   * Submissions are synchronous and one at a time: a component records its
//     ops after the device's current op list (stage_op_count), runs exactly
//     that range and truncates the list back to where it found it, so ops
//     another component recorded but has not run yet survive. It never runs
//     while a split submission slot is encoded or pending (stage_slots_busy).
//   * Buffer handles, saved graphs and compiled pipelines are shared tables;
//     a component only uses the handles it created. The device cannot free a
//     single buffer: what a component allocated stays resident until the
//     session closes, even after the component closes. Size components (and
//     the order they open in) for the whole session.
//   * Calls are single-threaded: the device has no locking.
#ifndef QUENCH_STAGE_SESSION_H
#define QUENCH_STAGE_SESSION_H

#include <stddef.h>
#include <stdint.h>

typedef struct qd_stage_session qd_stage_session;

// Open the stage device on metallib. NULL with a message when a session is
// already open, or Metal cannot open the library.
qd_stage_session *qd_stage_session_open(const char *metallib, char *error,
                                        size_t error_size);
// Close the device. Returns -1 (and leaves the session open) while
// components still borrow it; NULL is a no-op returning 0.
int qd_stage_session_close(qd_stage_session *s);

// Components count themselves in and out (qd_engine_open_in_session does it
// for engines; hosts do it for modules without their own entry point, such as
// the audio decoder). borrow returns -1 for NULL or a closed session.
int qd_stage_session_borrow(qd_stage_session *s);
void qd_stage_session_return(qd_stage_session *s);
uint32_t qd_stage_session_borrowers(const qd_stage_session *s);
const char *qd_stage_session_metallib(const qd_stage_session *s);

// The session open in this process, or NULL.
qd_stage_session *qd_stage_session_current(void);

#endif
