// A lane library that says when it is loaded (tests/server_paths_test.py,
// tests/server_security_http_test.py).
#include <stdio.h>

__attribute__((constructor)) static void loaded(void) {
  fputs("planted code ran\n", stderr);
}
