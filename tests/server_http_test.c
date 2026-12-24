// How quench-server reads requests, answers web pages, sends events and shares
// its connection threads (src/server_http.c, src/server_connections.c), over
// loopback sockets. No model, no GPU.
#include "../src/server_http.h"

#include <arpa/inet.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define CHECK(ok)                                                                                  \
  do {                                                                                             \
    if (!(ok)) {                                                                                   \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #ok);                                     \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void rest(double seconds) {
  nanosleep(&(struct timespec){.tv_sec = (time_t)seconds,
                               .tv_nsec = (long)((seconds - (double)(time_t)seconds) * 1e9)}, NULL);
}

static int listen_on(struct sockaddr_in *address) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  *address = (struct sockaddr_in){.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
  socklen_t size = sizeof *address;
  CHECK(fd >= 0 && !bind(fd, (struct sockaddr *)address, size) && !listen(fd, 64) &&
        !getsockname(fd, (struct sockaddr *)address, &size));
  return fd;
}

static int join(const struct sockaddr_in *address) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  CHECK(fd >= 0 && !connect(fd, (const struct sockaddr *)address, sizeof *address));
  return fd;
}

// A connected pair: the server's end in *c, the client's end returned.
static int connected(connection *c, double read_s) {
  struct sockaddr_in address;
  int listener = listen_on(&address), client = join(&address);
  *c = (connection){.fd = accept(listener, NULL, NULL), .read_s = read_s};
  CHECK(c->fd >= 0);
  close(listener);
  return client;
}

static void put(int fd, const char *text) {
  CHECK(write(fd, text, strlen(text)) == (ssize_t)strlen(text));
}

// 1 when the peer has sent something, or left, within the time.
static int stirs(int fd, int ms) {
  struct pollfd p = {.fd = fd, .events = POLLIN};
  return poll(&p, 1, ms) == 1;
}

// Everything up to the end of the stream, or what came before a reset.
static const char *all_of(int fd) {
  static char text[8192];
  size_t len = 0;
  for (ssize_t n; len < sizeof text - 1 && stirs(fd, 10000) &&
                  (n = read(fd, text + len, sizeof text - 1 - len)) > 0;)
    len += (size_t)n;
  text[len] = 0;
  return text;
}

// ---- Reading ----------------------------------------------------------------

static void head_comes_first(void) {
  connection c;
  request r;
  // The headers are enough to refuse a request. The client has not been told
  // to send its body, and it need not have sent any of it.
  int client = connected(&c, 5);
  put(client, "POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: localhost:8090\r\nOrigin: https://evil.example\r\n"
              "Authorization: Bearer wrong\r\nExpect: 100-continue\r\nContent-Length: 200000000\r\n\r\n");
  CHECK(!read_head(&c, &r));
  CHECK(!strcmp(r.method, "POST") && !strcmp(r.path, "/v1/chat/completions?x=1") && r.http11);
  CHECK(!strcmp(r.host, "localhost:8090") && !strcmp(r.origin, "https://evil.example") &&
        !strcmp(r.authorization, "Bearer wrong"));
  CHECK(r.length == 200000000 && r.expect_continue && r.unread && !r.body_len);
  CHECK(!stirs(client, 50));
  request_free(&r);
  close(client), close(c.fd);

  // A body split across packets, announced by its length.
  client = connected(&c, 5);
  put(client, "POST / HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 11\r\n\r\nhello");
  CHECK(!read_head(&c, &r) && r.unread && r.body_len == 5);
  put(client, " world");
  CHECK(!read_body(&c, &r) && !r.unread && r.body_len == 11 && !strcmp(r.body, "hello world"));
  request_free(&r);
  close(c.fd);
  CHECK(!strcmp(all_of(client), "HTTP/1.1 100 Continue\r\n\r\n"));
  close(client);

  // The same in chunks.
  client = connected(&c, 5);
  put(client, "POST / HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhel");
  CHECK(!read_head(&c, &r) && r.unread);
  put(client, "lo\r\n6\r\n world\r\n0\r\n\r\n");
  CHECK(!read_body(&c, &r) && !r.unread && r.body_len == 11 && !strcmp(r.body, "hello world"));
  request_free(&r);
  close(client), close(c.fd);

  // No body, and no Origin or Host.
  client = connected(&c, 5);
  put(client, "GET /health HTTP/1.0\r\n\r\n");
  CHECK(!read_head(&c, &r) && !r.unread && !r.http11 && !r.host && !r.origin);
  CHECK(!read_body(&c, &r) && !r.body_len);
  request_free(&r);
  close(client), close(c.fd);

  static const struct {
    const char *text;
    int status;
  } bad[] = {{"GET / HTTP/1.1\r\nHost: localhost\r\nHost: evil.example\r\n\r\n", 400},
             {"GET / HTTP/1.1\r\nOrigin: http://localhost\r\norigin: https://evil.example\r\n\r\n", 400},
             {"GET / HTTP/1.1\r\nHost : localhost\r\n\r\n", 400},
             {"POST / HTTP/1.1\r\nContent-Length: 268435457\r\n\r\n", 413},
             {"nonsense\r\n\r\n", 400}};
  for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
    client = connected(&c, 5);
    put(client, bad[i].text);
    CHECK(read_head(&c, &r) == bad[i].status);
    request_free(&r);
    close(client), close(c.fd);
  }
}

static void *trickle(void *context) {
  int fd = *(int *)context;
  for (int i = 0; i < 100 && send(fd, "x", 1,
#ifdef MSG_NOSIGNAL
                                  MSG_NOSIGNAL
#else
                                  0
#endif
                                  ) == 1; ++i)
    rest(0.05);
  return NULL;
}

static void slow_clients(void) {
  connection c;
  request r;
  // Silent from the start: there is nobody to answer.
  int client = connected(&c, 0.2);
  double start = now();
  CHECK(read_head(&c, &r) == -1);
  request_free(&r);
  CHECK(now() - start < 2);
  close(client), close(c.fd);

  // One byte at a time, never stopping, in the headers and then in the body.
  for (int body = 0; body < 2; ++body) {
    client = connected(&c, 0.4);
    put(client, body ? "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1000\r\n\r\n" : "GET / HTTP/1.1\r\nX: ");
    pthread_t thread;
    CHECK(!pthread_create(&thread, NULL, trickle, &client));
    start = now();
    int status = read_head(&c, &r);
    if (body) {
      CHECK(!status);
      status = read_body(&c, &r);
    }
    CHECK(status == 408 && now() - start < 2);
    request_free(&r);
    shutdown(c.fd, SHUT_RDWR);
    pthread_join(thread, NULL);
    close(client), close(c.fd);
  }
}

// ---- Answering --------------------------------------------------------------

static void *refused_upload(void *context) {
  // Sends all of a large body before it looks at the answer.
  int fd = *(int *)context;
  char block[65536];
  memset(block, 'x', sizeof block);
  put(fd, "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4194304\r\n\r\n");
  for (int i = 0; i < 64; ++i)
    for (size_t sent = 0; sent < sizeof block;) {
      ssize_t n = write(fd, block + sent, sizeof block - sent);
      if (n <= 0)
        return "";
      sent += (size_t)n;
    }
  return (void *)(uintptr_t)all_of(fd);
}

static void answers(void) {
  connection c;
  request r;
  // Nothing about web pages in an answer to a tool.
  int client = connected(&c, 5);
  respond(&c, 200, "text/plain", "hi", 2);
  close(c.fd);
  CHECK(!strcmp(all_of(client), "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n"
                                "Connection: close\r\n\r\nhi"));
  close(client);
  client = connected(&c, 5);
  open_stream(&c);
  close(c.fd);
  CHECK(!strcmp(all_of(client), "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                                "Cache-Control: no-cache\r\nConnection: close\r\n\r\n"));
  close(client);

  // An allowed page, and only that one, may read each kind of answer.
  for (int kind = 0; kind < 3; ++kind) {
    client = connected(&c, 5);
    allow_page(&c, "http://localhost:3000");
    kind == 0 ? respond(&c, 200, "text/plain", "hi", 2) : kind == 1 ? open_stream(&c) : respond_preflight(&c);
    close(c.fd);
    const char *text = all_of(client);
    CHECK(strstr(text, "\r\nAccess-Control-Allow-Origin: http://localhost:3000\r\nVary: Origin\r\n"));
    CHECK(!strchr(strstr(text, "Allow-Origin"), '*') || kind == 2);
    CHECK(kind < 2 || strstr(text, "\r\nAccess-Control-Allow-Headers: Authorization, *\r\n"));
    close(client);
  }

  // A refused client that is still sending gets to read why.
  client = connected(&c, 5);
  pthread_t thread;
  CHECK(!pthread_create(&thread, NULL, refused_upload, &client));
  CHECK(!read_head(&c, &r) && r.unread);
  respond_error(&c, 401, "invalid_request_error", "invalid_api_key", "wrong key");
  drain(&c, &r);
  request_free(&r);
  close(c.fd);
  void *seen;
  pthread_join(thread, &seen);
  CHECK(!strncmp(seen, "HTTP/1.1 401 Unauthorized\r\n", 27) && strstr(seen, "invalid_api_key"));
  close(client);
}

static void events(void) {
  connection c;
  int client = connected(&c, 5);
  open_stream(&c);
  send_event(&c, json_pack("{s:s}", "text", "\xC3\xA9"));
  CHECK(!c.broken);
  close(c.fd);
  CHECK(strstr(all_of(client), "\r\n\r\ndata: {\"text\":\"\xC3\xA9\"}\n\n"));
  close(client);
  // A lone surrogate is not UTF-8, so json_pack makes nothing of it, and
  // json_dumps nothing of a string that holds one.
  json_t *broken[] = {json_pack("{s:s}", "text", "\xED\xA0\x80"),
                      json_pack("{s:o}", "text", json_string_nocheck("\xED\xA0\x80"))};
  CHECK(!broken[0] && broken[1]);
  for (int i = 0; i < 2; ++i) {
    client = connected(&c, 5);
    open_stream(&c);
    send_event(&c, broken[i]);
    CHECK(c.broken);
    close(c.fd);
    CHECK(strstr(all_of(client), "\r\n\r\ndata: {\"error\":"));
    close(client);
  }
}

// Reads a socket buffer's worth now and then.
static void *sip(void *context) {
  int fd = *(int *)context;
  static char data[1 << 20];
  for (int i = 0; i < 100; ++i) {
    rest(0.2);
    if (recv(fd, data, sizeof data, 0) <= 0)
      break;
  }
  return NULL;
}

// ---- Clients that leave or stop reading ----------------------------------------

static void leaving(void) {
  connection c;
  char block[65536];
  // Still there and waiting: nothing is written.
  int client = connected(&c, 5);
  c.http11 = 1;
  CHECK(!client_left(&c, 1) && !c.probed && !stirs(client, 20));
  // Closed its write side: one interim response, then the reply.
  shutdown(client, SHUT_WR);
  CHECK(stirs(c.fd, 5000));
  CHECK(!client_left(&c, 1) && c.probed && !client_left(&c, 0) && !client_left(&c, 1));
  respond(&c, 200, "text/plain", "hi", 2);
  close(c.fd);
  const char *text = all_of(client);
  CHECK(!strncmp(text, "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\n", 42) && strstr(text, "\r\n\r\nhi"));
  close(client);
  // Gone: seen at once with a wait, else by a later call.
  for (int wait = 0; wait < 2; ++wait) {
    client = connected(&c, 5);
    c.http11 = 1;
    close(client);
    CHECK(stirs(c.fd, 5000));
    int left = client_left(&c, wait);
    for (int i = 0; !left && i < 100; ++i) {
      rest(0.01);
      left = client_left(&c, wait);
    }
    CHECK(left && c.broken);
    close(c.fd);
  }
  // No interim response for HTTP/1.0, nor once the status line is out.
  for (int answered = 0; answered < 2; ++answered) {
    client = connected(&c, 5);
    c.http11 = answered;
    if (answered)
      respond(&c, 200, "text/plain", "hi", 2);
    shutdown(client, SHUT_WR);
    CHECK(stirs(c.fd, 5000));
    CHECK(!client_left(&c, 1) && !c.probed);
    close(c.fd);
    CHECK(!strstr(all_of(client), "100 Continue"));
    close(client);
  }

  // A client that never reads, whether or not it closed its write side.
  memset(block, 'x', sizeof block);
  for (int half = 0; half < 2; ++half) {
    client = connected(&c, 5);
    if (half)
      shutdown(client, SHUT_WR);
    hold_engine(&c);
    CHECK(c.stall_s > 0 && c.stall_left >= c.stall_s);
    c.stall_s = 0.3;
    c.stall_left = 10;
    double start = now();
    for (int i = 0; i < 1000 && !send_all(&c, block, sizeof block); ++i)
      ;
    CHECK(c.broken && c.stalled && now() - start >= 0.3 && now() - start < 3);
    close(client), close(c.fd);
  }
  // One that reads a little before each limit runs out of the total.
  client = connected(&c, 5);
  hold_engine(&c);
  c.stall_s = 0.5;
  c.stall_left = 1;
  pthread_t thread;
  CHECK(!pthread_create(&thread, NULL, sip, &client));
  double start = now();
  for (int i = 0; i < 1000 && !send_all(&c, block, sizeof block); ++i)
    ;
  CHECK(c.broken && c.stalled && now() - start < 8);
  shutdown(c.fd, SHUT_RDWR);
  pthread_join(thread, NULL);
  close(client), close(c.fd);
}

// ---- Threads ----------------------------------------------------------------

typedef struct {
  pthread_mutex_t lock;
  pthread_cond_t changed;
  int answering, release;
} stage;

// Answers "GET /hold" once released and everything else at once.
static void serve(void *context, int fd, sc_place *place) {
  stage *s = context;
  connection c = {.fd = fd, .place = place, .read_s = place ? 30 : 0.3};
  request r;
  if (!read_head(&c, &r) && !read_body(&c, &r) && (!place || !sc_arrived(place))) {
    pthread_mutex_lock(&s->lock);
    if (!strcmp(r.path, "/hold")) {
      ++s->answering;
      pthread_cond_broadcast(&s->changed);
      while (!s->release)
        pthread_cond_wait(&s->changed, &s->lock);
    }
    pthread_mutex_unlock(&s->lock);
    respond(&c, 200, "text/plain", "ok", 2);
  }
  request_free(&r);
}

typedef struct {
  sc_pool *pool;
  int listener;
} door;

static void *keep_door(void *context) {
  door *d = context;
  sc_accept(d->pool, d->listener);
  return NULL;
}

static double ask(const struct sockaddr_in *address) {
  double start = now();
  int fd = join(address);
  put(fd, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
  CHECK(strstr(all_of(fd), "\r\n\r\nok"));
  close(fd);
  return now() - start;
}

static void threads(void) {
  enum { LIMIT = 4 };
  static stage s = {.lock = PTHREAD_MUTEX_INITIALIZER, .changed = PTHREAD_COND_INITIALIZER};
  static sc_pool pool = {.serve = serve, .context = &s, .limit = LIMIT};
  static door d = {.pool = &pool};
  struct sockaddr_in address;
  d.listener = listen_on(&address);
  CHECK(!sc_init(&pool));
  pthread_t keeper;
  CHECK(!pthread_create(&keeper, NULL, keep_door, &d));

  // A request being answered keeps its thread however many clients stay silent.
  int held = join(&address);
  put(held, "GET /hold HTTP/1.1\r\nHost: localhost\r\n\r\n");
  pthread_mutex_lock(&s.lock);
  while (!s.answering)
    pthread_cond_wait(&s.changed, &s.lock);
  pthread_mutex_unlock(&s.lock);
  int silent[3 * LIMIT];
  for (int i = 0; i < 3 * LIMIT; ++i) {
    silent[i] = join(&address);
    if (i % 2)
      put(silent[i], "GET /health HTTP/1.1\r\n"); // and then nothing
    rest(0.01);
  }
  CHECK(ask(&address) < 2 && ask(&address) < 2);
  CHECK(sc_busy(&pool) <= LIMIT);
  CHECK(!stirs(held, 0));
  // The oldest silent ones were dropped, the newest is still welcome.
  CHECK(stirs(silent[0], 2000) && !strlen(all_of(silent[0])));
  put(silent[3 * LIMIT - 1], "Host: localhost\r\n\r\n");
  CHECK(strstr(all_of(silent[3 * LIMIT - 1]), "\r\n\r\nok"));

  // Every thread is answering: the accepting thread takes over, and a silent
  // client holds it for a moment only.
  int busy[LIMIT - 1];
  for (int i = 0; i < LIMIT - 1; ++i) {
    busy[i] = join(&address);
    put(busy[i], "GET /hold HTTP/1.1\r\nHost: localhost\r\n\r\n");
  }
  pthread_mutex_lock(&s.lock);
  while (s.answering < LIMIT)
    pthread_cond_wait(&s.changed, &s.lock);
  pthread_mutex_unlock(&s.lock);
  int stranger = join(&address);
  CHECK(ask(&address) < 3);
  close(stranger);

  pthread_mutex_lock(&s.lock);
  s.release = 1;
  pthread_cond_broadcast(&s.changed);
  pthread_mutex_unlock(&s.lock);
  CHECK(strstr(all_of(held), "\r\n\r\nok"));
  for (int i = 0; i < LIMIT - 1; ++i) {
    CHECK(strstr(all_of(busy[i]), "\r\n\r\nok"));
    close(busy[i]);
  }
  close(held);
  for (int i = 0; i < 3 * LIMIT; ++i)
    close(silent[i]);
  double until = now() + 5;
  while (sc_busy(&pool) && now() < until)
    rest(0.01);
  CHECK(!sc_busy(&pool));
  shutdown(d.listener, SHUT_RDWR);
  close(d.listener);
  CHECK(!pthread_join(keeper, NULL)); // sc_accept ends with its listener
}

int main(void) {
  alarm(120); // a hang is a failure
  signal(SIGPIPE, SIG_IGN);
  head_comes_first();
  slow_clients();
  answers();
  events();
  leaving();
  threads();
  puts("server http: requests, answers, events and threads passed");
  return 0;
}
