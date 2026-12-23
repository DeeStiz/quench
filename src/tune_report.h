#ifndef QUENCH_TUNE_REPORT_H
#define QUENCH_TUNE_REPORT_H
#include "tuning.h"
#include <stdio.h>
#include <time.h>

typedef enum { TUNE_READ, TUNE_MEASURED, TUNE_UNSAVED } tune_origin;

// What `quench tune` says about a profile. The model part is a checkpoint's
// own trials, and `model` is NULL without --model.
typedef struct {
  tune_origin origin;
  time_t when, now; // when a saved profile was written, or 0 if unknown
  int explain;
  const char *model;
  int nvfp4, model_measured;
  int chunk[4]; // by tune_policy
  int mtp_tried, mtp, draft_tried, cap;
  double slope;
} tune_report;

// The choices Quench uses without a profile.
tune_plan tune_builtin(void);
void tune_report_print(FILE *f, const tune_plan *plan, const tune_report *r);

#endif
