#include "decision.h"
#include "version.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
  if (argc == 2 && quench_is_version_flag(argv[1])) {
    quench_print_version("quench-decision");
    return 0;
  }
  char path[PATH_MAX];
  const char *slash = strrchr(argv[0], '/');
  snprintf(path, sizeof path, "%.*sstages.metallib", slash ? (int)(slash + 1 - argv[0]) : 0, argv[0]);
  const char *library = path, *device = "metal";
  int i = 2;
  for (; i + 1 < argc; i += 2) {
    if (!strcmp(argv[i], "--device"))
      device = argv[i + 1];
    else if (!strcmp(argv[i], "--metallib"))
      library = argv[i + 1];
    else
      break;
  }
  if (i != argc || (strcmp(device, "metal") && strcmp(device, "cpu"))) {
    fprintf(stderr, "usage: quench-decision MODEL_DIR [--device metal|cpu] [--metallib PATH] < request.json\n");
    return 2;
  }
  json_error_t e;
  json_t *body = json_loadf(stdin, JSON_REJECT_DUPLICATES, &e);
  if (!body) {
    fprintf(stderr, "invalid JSON: %s\n", e.text);
    return 2;
  }
  char error[512];
  decision *d = decision_open(argv[1], error, sizeof error);
  decision_backend backend = {.metallib = !strcmp(device, "metal") ? library : NULL};
  int status;
  json_t *result = d ? decision_read(d, body, &backend, &status, error, sizeof error) : NULL;
  decision_close(d);
  json_decref(body);
  if (!result) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  json_dumpf(result, stdout, 0);
  putchar('\n');
  json_decref(result);
  return 0;
}
