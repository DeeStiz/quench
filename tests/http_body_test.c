// Exercise every split in the chunk headers, payloads, delimiters and trailers.
#include "../src/http_body.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void headers(void) {
  char empty[] = "";
  char fixed[] = "Content-Length: 0\r\n";
  char fields[] = "cOntent-Length: 0017 \t\r\nContent-Length:\t17\r\n"
                  "Authorization: Bearer demo\r\nHost: localhost:8090\r\n";
  char chunks[] = "Transfer-Encoding: ChUnKeD\r\nExpect: 100-continue \r\n";
  qh_headers h;
  assert(!qh_parse(&h, empty, 0) && !h.length && !h.chunked && !h.authorization);
  assert(!qh_parse(&h, fixed, 0) && !h.length);
  assert(!qh_parse(&h, fields, 17) && h.length == 17 && !h.chunked);
  assert(!strcmp(h.authorization, "Bearer demo"));
  assert(!strcmp(h.host, "localhost:8090") && !h.origin);
  assert(!qh_parse(&h, chunks, 17) && h.chunked && h.expect_continue && !h.authorization);
  char page[] = "origin: \t https://a.example \r\nHOST:\r\n";
  assert(!qh_parse(&h, page, 0) && !strcmp(h.origin, "https://a.example") && !*h.host);

  char invalid[][96] = {
      "Content-Length: -1\r\n", "Content-Length:\r\n", "Content-Length: 1x\r\n",
      "Content-Length: 1\r\nContent-Length: 2\r\n", "Content-Length : 0\r\n",
      "Transfer-Encoding: chunked\r\nContent-Length: 0\r\n",
      "Transfer-Encoding: other\r\n", "Content-Length: 2", "no colon\r\n",
      // The first might be checked and the second believed.
      "Host: localhost\r\nhost: a.example\r\n", "Host:\r\nHost: localhost\r\n",
      "Origin: http://localhost\r\nOrigin: https://a.example\r\n"};
  for (size_t i = 0; i < sizeof invalid / sizeof *invalid; ++i)
    assert(qh_parse(&h, invalid[i], 17) == 400);
  char large[] = "Content-Length: 18\r\n";
  char overflow[] = "Content-Length: 18446744073709551616\r\n";
  assert(qh_parse(&h, large, 17) == 413);
  assert(qh_parse(&h, overflow, SIZE_MAX) == 413);
}

static void splits(const char *wire, size_t n, const char *expected, size_t len) {
  char buf[256];
  assert(n <= sizeof buf);
  for (size_t split = 0; split < n; ++split) {
    qh_chunks s = {0};
    memcpy(buf, wire, split);
    assert(qh_decode(&s, buf, split, n) == QH_MORE);
    // Include byte-by-byte delivery and migration to a new allocation.
    char next[sizeof buf];
    memcpy(next, buf, split);
    for (size_t i = split; i < n; ++i) {
      next[i] = wire[i];
      int result = qh_decode(&s, next, i + 1, n);
      assert(result == (i + 1 == n ? QH_DONE : QH_MORE));
      assert(s.decoded <= s.pos && s.pos <= s.scanned && s.scanned <= i + 1);
    }
    assert(s.decoded == len && !memcmp(next, expected, len));
  }
}

int main(void) {
  headers();
  const char empty[] = "0\r\n\r\n";
  const char wire[] = "4;id=1\r\ncaf\xc3\r\n1\r\n\xa9\r\n"
                      "A \t;id=2\r\n0123456789\r\na\r\nabcdefghij\r\n"
                      "3\r\n\0\r\n\r\n00;end\r\nX-Tag: ok\r\nX-More: 42\r\n\r\n";
  const char body[] = "café0123456789abcdefghij\0\r\n";
  splits(empty, sizeof empty - 1, "", 0);
  splits(wire, sizeof wire - 1, body, sizeof body - 1);
  char invalid[][32] = {"X\r\n", "1z\r\n", "\r\n", "0\n", "1\r\nx!!", "0\r\n\n"};
  for (size_t i = 0; i < sizeof invalid / sizeof *invalid; ++i)
    assert(qh_decode(&(qh_chunks){0}, invalid[i], strlen(invalid[i]), 32) == 400);
  char large[] = "10000000000000000\r\n";
  assert(qh_decode(&(qh_chunks){0}, large, strlen(large), SIZE_MAX) == 413);
  assert(qh_decode(&(qh_chunks){0}, large, strlen(large), 8) == 413);
  puts("HTTP body framing and incremental reads passed");
  return 0;
}
