// Which Host and Origin headers quench-server accepts (src/server_access.c).
#include "../src/server_access.h"

#include <stdio.h>
#include <string.h>

static int failures;

static void expect(int got, int want, const char *what, const char *value) {
  if (got != want) {
    fprintf(stderr, "%s \"%s\": %d, expected %d\n", what, value ? value : "(none)", got, want);
    ++failures;
  }
}

static int host_ok(const sa_rules *r, const char *host, const char *local) {
  return sa_check(r, host, NULL, local) == SA_OK;
}

static int origin_ok(const sa_rules *r, const char *origin, const char *host) {
  return sa_check(r, host, origin, "127.0.0.1") == SA_OK;
}

int main(void) {
  sa_rules plain = {.bind = "127.0.0.1"};
  static const char *const local[] = {
      NULL, "localhost", "localhost:8090", "LocalHost:1", "127.0.0.1", "127.0.0.1:8090",
      "127.8.9.1:8090", "[::1]", "[::1]:8090", "localhost:"};
  static const char *const foreign[] = {
      "", "evil.example", "evil.example:8090", "localhost.evil.example", "127.0.0.1.evil.example:8090",
      "evil.example:127.0.0.1", "localhost:8090.evil.example", "localhost:80901234", "xlocalhost",
      "localhostx", "[::1", "::1", "[::2]", "[::1]x", "0.0.0.0:8090", "192.168.1.20:8090", "10.0.0.1",
      "1270.0.0.1", "127.0.0", "user@localhost", "localhost,evil.example", "mac.local:8090"};
  for (size_t i = 0; i < sizeof local / sizeof *local; ++i)
    expect(host_ok(&plain, local[i], "127.0.0.1"), 1, "Host", local[i]);
  for (size_t i = 0; i < sizeof foreign / sizeof *foreign; ++i)
    expect(host_ok(&plain, foreign[i], "127.0.0.1"), 0, "Host", foreign[i]);

  // Listening elsewhere adds that address, and 0.0.0.0 the one connected to.
  sa_rules lan = {.bind = "192.168.1.20"}, any = {.bind = "0.0.0.0"};
  expect(host_ok(&lan, "192.168.1.20:8090", "192.168.1.20"), 1, "bound Host", "192.168.1.20");
  expect(host_ok(&lan, "192.168.1.21:8090", "192.168.1.20"), 0, "bound Host", "192.168.1.21");
  expect(host_ok(&lan, "localhost:8090", "192.168.1.20"), 1, "bound Host", "localhost");
  expect(host_ok(&any, "192.168.1.20:8090", "192.168.1.20"), 1, "any Host", "192.168.1.20");
  expect(host_ok(&any, "192.168.1.21:8090", "192.168.1.20"), 0, "any Host", "192.168.1.21");
  expect(host_ok(&any, "evil.example:8090", "192.168.1.20"), 0, "any Host", "evil.example");
  expect(host_ok(&any, "0.0.0.0:8090", "127.0.0.1"), 1, "any Host", "0.0.0.0");

  // A page the server's own host serves is no stranger. Every other one is.
  expect(origin_ok(&plain, "http://localhost:8090", "localhost:8090"), 1, "own page", "http");
  expect(origin_ok(&plain, "https://LOCALHOST:8443", "localhost:8443"), 1, "own page", "https");
  static const char *const pages[] = {
      "https://evil.example", "http://localhost", "http://localhost:3000", "http://127.0.0.1:8090",
      "null", "", "localhost:8090", "ftp://localhost:8090", "http://localhost:8090/",
      "http://localhost:8090.evil.example", "http://evil.example/localhost:8090"};
  for (size_t i = 0; i < sizeof pages / sizeof *pages; ++i) {
    expect(origin_ok(&plain, pages[i], "localhost:8090"), 0, "Origin", pages[i]);
    expect(origin_ok(&plain, pages[i], NULL), 0, "Origin without Host", pages[i]);
  }

  // --allow-origin: exactly these pages, and requests addressed to their host.
  sa_rules some = {.bind = "127.0.0.1"};
  static const char *const good[] = {"http://localhost:3000", "https://chat.example:443", "http://mac.local:80",
                                     "app://obsidian.md", "vscode-webview://0a1B-2c", "http://[fd00::1]:8080"};
  for (size_t i = 0; i < sizeof good / sizeof *good; ++i)
    expect(sa_allow(&some, good[i]), 0, "allow", good[i]);
  static const char *const bad[] = {
      "", "*", "null", "localhost:3000", "http://", "http:///", "http://localhost:3000/", "http://a/b", "http://*.example",
      "http://a b", "http://a\r\nX: y", "http://user@host", "://host", "1http://host", "ht tp://host", "http://a:b",
      "http://a,http://b", "http://a:123456", "file://"};
  for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i)
    expect(sa_allow(&some, bad[i]), -1, "allow", bad[i]);
  static const struct {
    const char *origin;
    int ok;
  } allowed[] = {{"http://localhost:3000", 1}, {"HTTP://LOCALHOST:3000", 1},  {"http://localhost:3001", 0},
                 {"https://localhost:3000", 0}, {"http://localhost:30001", 0}, {"https://chat.example", 1},
                 {"http://chat.example", 0},    {"https://chat.example.evil", 0}, {"http://mac.local", 1},
                 {"app://obsidian.md", 1},      {"vscode-webview://0a1b-2c", 1}, {"http://[fd00::1]:8080", 1},
                 {"https://evil.example", 0},   {"null", 0}};
  for (size_t i = 0; i < sizeof allowed / sizeof *allowed; ++i)
    expect(origin_ok(&some, allowed[i].origin, "localhost:8090"), allowed[i].ok, "Origin", allowed[i].origin);
  expect(host_ok(&some, "mac.local:8090", "127.0.0.1"), 1, "allowed Host", "mac.local");
  expect(host_ok(&some, "chat.example", "127.0.0.1"), 1, "allowed Host", "chat.example");
  expect(host_ok(&some, "[fd00::1]:1", "127.0.0.1"), 1, "allowed Host", "[fd00::1]");
  expect(host_ok(&some, "evil.example", "127.0.0.1"), 0, "allowed Host", "evil.example");
  // Allowing https:// does not let in whoever can answer for http:// there.
  expect(sa_check(&some, "chat.example:8090", "http://chat.example:8090", NULL), SA_ORIGIN_REFUSED,
         "another page of an allowed host", "http://chat.example:8090");
  expect(sa_check(&some, "chat.example", "https://chat.example", NULL), SA_OK, "allowed page", "https");
  // The host is judged first: a hostile name cannot borrow an allowed page.
  expect(sa_check(&some, "evil.example", "https://chat.example", NULL), SA_HOST_REFUSED, "Host", "evil.example");

  sa_rules full = {.bind = "127.0.0.1"};
  for (int i = 0; i < SA_MAX_ORIGINS; ++i)
    expect(sa_allow(&full, "http://a"), 0, "allow", "http://a");
  expect(sa_allow(&full, "http://b"), -1, "allow one too many", "http://b");
  char longest[SA_ORIGIN_SIZE + 1];
  memset(longest, 'a', sizeof longest);
  memcpy(longest, "http://", 7);
  longest[SA_ORIGIN_SIZE] = 0;
  sa_rules one = {.bind = "127.0.0.1"};
  expect(sa_allow(&one, longest), -1, "allow", "a long origin");
  longest[SA_ORIGIN_SIZE - 1] = 0;
  expect(sa_allow(&one, longest), 0, "allow", "the longest origin");
  expect(origin_ok(&one, longest, NULL), 1, "Origin", "the longest origin");

  if (!failures)
    puts("server access: the Host and Origin rules passed");
  return failures != 0;
}
