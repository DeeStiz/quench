// HTTP/1.1 body framing for the one-request-per-connection chat server.
#ifndef QUENCH_HTTP_BODY_H
#define QUENCH_HTTP_BODY_H
#include <stddef.h>

enum { QH_DONE = 0, QH_MORE = 1 };

// Zero-initialize once per request. Offsets stay valid when the buffer grows.
typedef struct {
  size_t pos, scanned, remaining, decoded;
  int trailers;
} qh_chunks;

typedef struct {
  const char *authorization, *host, *origin;
  size_t length;
  int chunked, expect_continue;
} qh_headers;

// Parse a NUL-terminated sequence of CRLF-terminated fields in place. The
// strings point into fields. Returns 0 or an HTTP error. Host and Origin
// decide who is answered, so a request that repeats one is an error.
int qh_parse(qh_headers *out, char *fields, size_t limit);

// Append wire bytes at the previous received count. The decoder compacts
// complete chunks in place. Returns QH_MORE, QH_DONE, or an HTTP error.
// After QH_DONE the first decoded bytes of the buffer are the body.
int qh_decode(qh_chunks *s, char *buf, size_t received, size_t limit);

#endif
