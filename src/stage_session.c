// Stage session bookkeeping. See stage_session.h.
#include "stage_session.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Shared Metal 4 runtime bridge (src/stage_device.m).
int stage_open(const char *path);
const char *stage_open_error(void);
void stage_close(void);

struct qd_stage_session {
  uint32_t borrowers;
  char metallib[4096];
};

static qd_stage_session *current;

qd_stage_session *qd_stage_session_open(const char *metallib, char *error,
                                        size_t error_size) {
  if (current) {
    if (error_size)
      snprintf(error, error_size,
               "a stage session is already open in this process (%s)",
               current->metallib);
    return NULL;
  }
  if (!metallib || strlen(metallib) >= sizeof current->metallib) {
    if (error_size)
      snprintf(error, error_size, "invalid metallib path");
    return NULL;
  }
  qd_stage_session *s = calloc(1, sizeof *s);
  if (!s) {
    if (error_size)
      snprintf(error, error_size, "out of memory");
    return NULL;
  }
  snprintf(s->metallib, sizeof s->metallib, "%s", metallib);
  if (stage_open(metallib)) {
    // stage_open may have created some objects before failing.
    stage_close();
    free(s);
    if (error_size)
      snprintf(error, error_size, "%s", stage_open_error());
    return NULL;
  }
  current = s;
  return s;
}

int qd_stage_session_close(qd_stage_session *s) {
  if (!s)
    return 0;
  if (s->borrowers)
    return -1;
  stage_close();
  if (current == s)
    current = NULL;
  free(s);
  return 0;
}

int qd_stage_session_borrow(qd_stage_session *s) {
  if (!s || s != current)
    return -1;
  ++s->borrowers;
  return 0;
}

void qd_stage_session_return(qd_stage_session *s) {
  if (s && s->borrowers)
    --s->borrowers;
}

uint32_t qd_stage_session_borrowers(const qd_stage_session *s) {
  return s ? s->borrowers : 0;
}

const char *qd_stage_session_metallib(const qd_stage_session *s) {
  return s ? s->metallib : NULL;
}

qd_stage_session *qd_stage_session_current(void) { return current; }
