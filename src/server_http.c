// HTTP wire framing, responses, and URL decoding for quench-server.
#include "server_http.h"
#include "api_anthropic.h"
#include "http_body.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

void hold_engine(connection *c) {
  c->stall_s = STALL_S;
  c->stall_left = STALL_TOTAL_S;
  // Darwin's send() waits despite MSG_DONTWAIT.
  int flags = fcntl(c->fd, F_GETFL);
  if (flags >= 0)
    fcntl(c->fd, F_SETFL, flags | O_NONBLOCK);
}

// Waits for room in a full socket. -1 when the client has not read in time.
static int await_room(connection *c) {
  double start = now(), limit = c->stall_s < c->stall_left ? c->stall_s : c->stall_left;
  for (;;) {
    double spent = now() - start;
    if (spent >= limit) {
      c->stall_left -= spent;
      c->stalled = 1;
      return -1;
    }
    struct pollfd room = {.fd = c->fd, .events = POLLOUT};
    if (poll(&room, 1, (int)((limit - spent) * 1000) + 1) <= 0)
      continue;
    if (room.revents & (POLLOUT | POLLERR | POLLNVAL)) {
      c->stall_left -= now() - start;
      return 0;
    }
    // Darwin reports a write-half close at once, whether there is room or not.
    nanosleep(&(struct timespec){.tv_nsec = 10000000}, NULL);
  }
}

int send_all(connection *c, const char *data, size_t len) {
  while (len && !c->broken) {
    double start = c->profile ? now() : 0;
    ssize_t n = write(c->fd, data, len);
    int full = n < 0 && c->stall_s > 0 && (errno == EAGAIN || errno == EWOULDBLOCK);
    int retry = full ? !await_room(c) : n < 0 && errno == EINTR;
    if (c->profile)
      c->send_s += now() - start;
    if (retry)
      continue;
    if (n <= 0) {
      c->broken = 1;
      return -1;
    }
    data += n;
    len -= (size_t)n;
  }
  return c->broken ? -1 : 0;
}

atomic_int server_stopping;

// A client may finish writing and still be reading the response (RFC 9112
// section 9.6). On Darwin even a write-half close reports POLLHUP. Check
// for resets between blocks and let send_all detect failed writes.
int gone(connection *c) {
  if (atomic_load(&server_stopping))
    c->broken = 1;
  if (c->broken)
    return 1;
  int error = 0;
  socklen_t size = sizeof error;
  if (getsockopt(c->fd, SOL_SOCKET, SO_ERROR, &error, &size) == 0)
    c->broken = error != 0;
  else if (errno != EINTR)
    c->broken = 1;
  return c->broken;
}

int client_left(connection *c, int wait) {
  if (gone(c))
    return 1;
  char byte;
  if (c->probed || (!c->sse && (!c->http11 || c->answered)) ||
      recv(c->fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT) != 0)
    return 0;
  c->probed = 1;
  if (c->sse)
    send_all(c, ": queued\n\n", 10);
  else
    send_all(c, "HTTP/1.1 100 Continue\r\n\r\n", 25);
  if (wait)
    nanosleep(&(struct timespec){.tv_nsec = 5000000}, NULL); // the reset's round trip
  return wait ? gone(c) : c->broken;
}

const char *status_text(int status) {
  switch (status) {
  case 200: return "OK";
  case 204: return "No Content";
  case 400: return "Bad Request";
  case 401: return "Unauthorized";
  case 403: return "Forbidden";
  case 404: return "Not Found";
  case 408: return "Request Timeout";
  case 413: return "Payload Too Large";
  case 429: return "Too Many Requests";
  case 500: return "Internal Server Error";
  case 503: return "Service Unavailable";
  default: return "Error";
  }
}

void respond(connection *c, int status, const char *type,
                    const char *body, size_t len) {
  // A queued streaming request may already have its event-stream head (the
  // keep-alive). The status line is spent, so the body goes out as an event,
  // as a failure during generation does.
  if (c->sse) {
    if (c->anthropic)
      send_all(c, "event: error\n", 13);
    if (c->responses)
      send_all(c, "event: response.failed\n", 23);
    send_all(c, "data: ", 6);
    send_all(c, body, len);
    send_all(c, "\n\n", 2);
    return;
  }
  char head[1024], retry[48] = "";
  if (c->retry_after)
    snprintf(retry, sizeof retry, "Retry-After: %u\r\n", c->retry_after);
  int n = snprintf(head, sizeof head,
                   "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%s%s"
                   "Connection: close\r\n\r\n",
                   status, status_text(status), type, len, retry, c->cors);
  c->answered = 1;
  send_all(c, head, (size_t)n);
  send_all(c, body, len);
}

void respond_json(connection *c, int status, json_t *body) {
  char *text = body ? json_dumps(body, JSON_COMPACT) : NULL;
  if (text)
    respond(c, status, "application/json", text, strlen(text));
  else
    respond(c, 500, "application/json", "{}", 2);
  free(text);
  json_decref(body);
}

void respond_error(connection *c, int status, const char *type,
                          const char *code, const char *message) {
  if (c->anthropic) {
    respond_json(c, status, qa_error_json(status, type, message));
    return;
  }
  if (c->responses && c->sse) {
    respond_json(c, status,
                 json_pack("{s:s,s:i,s:{s:s,s:s,s:s,s:[],s:{s:s,s:s}}}", "type", "response.failed",
                           "sequence_number", 0, "response", "id", "resp_0", "object", "response",
                           "status", "failed", "output", "error", "code", code ? code : type,
                           "message", message));
    return;
  }
  respond_json(c, status,
               json_pack("{s:{s:s,s:s,s:s?}}", "error", "message", message,
                         "type", type, "code", code));
}

void respond_refusal(connection *c, const char *param, const char *message) {
  const char *type = "invalid_request_error", *openai = "response_format:";
  char named[600];
  const char *own = c->anthropic ? "output_config.format" : c->responses ? "text.format" : NULL;
  if (own && !strncmp(message, openai, strlen(openai))) {
    snprintf(named, sizeof named, "%s:%s", own, message + strlen(openai));
    message = named;
    param = own;
  }
  respond_json(c, 400, c->anthropic
                           ? qa_error_json(400, type, message)
                           : json_pack("{s:{s:s,s:s,s:s,s:n}}", "error", "message", message,
                                       "type", type, "param", param, "code"));
}

// "*" does not cover Authorization, which has to be named.
void respond_preflight(connection *c) {
  char head[1024];
  int n = snprintf(head, sizeof head,
                   "HTTP/1.1 204 No Content\r\n%s"
                   "Access-Control-Allow-Headers: Authorization, *\r\n"
                   "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                   "Connection: close\r\n\r\n", c->cors);
  c->answered = 1;
  send_all(c, head, (size_t)n);
}

void allow_page(connection *c, const char *origin) {
  snprintf(c->cors, sizeof c->cors,
           "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", origin);
}

static char *extract_header_value(const char *headers, const char *name) {
  size_t nlen = strlen(name);
  const char *p = headers;
  while (*p) {
    const char *eol = strstr(p, "\r\n");
    size_t line_len = eol ? (size_t)(eol - p) : strlen(p);
    if (line_len > nlen + 1 && strncasecmp(p, name, nlen) == 0 && p[nlen] == ':') {
      const char *v = p + nlen + 1;
      const char *end = p + line_len;
      while (v < end && (*v == ' ' || *v == '\t'))
        ++v;
      while (end > v && (end[-1] == ' ' || end[-1] == '\t'))
        --end;
      size_t vlen = (size_t)(end - v);
      char *out = malloc(vlen + 1);
      if (out) {
        memcpy(out, v, vlen);
        out[vlen] = 0;
      }
      return out;
    }
    if (!eol)
      break;
    p = eol + 2;
  }
  return NULL;
}

// Reads more of the request. Returns the bytes received, 0 when the client is
// gone, or -1 when it has fallen behind (server_http.h).
static ssize_t receive(connection *c, char *data, size_t size) {
  for (;;) {
    double left = c->deadline - now();
    if (left > c->read_s)
      left = c->read_s;
    struct pollfd ready = {.fd = c->fd, .events = POLLIN};
    int n = left > 0 ? poll(&ready, 1, (int)(left * 1000) + 1) : 0;
    if (!n)
      return -1;
    ssize_t got = n > 0 ? read(c->fd, data, size) : -1;
    if (got < 0 && errno == EINTR)
      continue;
    if (got <= 0)
      return 0;
    c->deadline += (double)got / READ_RATE;
    if (c->place)
      sc_heard(c->place);
    return got;
  }
}

static char *copy_field(const char *value, int *status) {
  char *copy = value ? strdup(value) : NULL;
  if (value && !copy)
    *status = 500;
  return copy;
}

int read_head(connection *c, request *r) {
  memset(r, 0, sizeof *r);
  c->deadline = now() + c->read_s;
  size_t len = 0;
  char *buf = r->body = malloc(MAX_HEADER + 1);
  if (!buf)
    return 500;
  r->unread = 1;
  char *end = NULL;
  while (!end) {
    if (len == MAX_HEADER)
      return 413;
    ssize_t n = receive(c, buf + len, MAX_HEADER - len);
    if (n <= 0)
      return n && len ? 408 : -1;
    // Only the last three header bytes can start a split delimiter.
    char *scan = buf + (len > 3 ? len - 3 : 0);
    len += (size_t)n;
    buf[len] = 0;
    end = strstr(scan, "\r\n\r\n");
  }
  size_t head = (size_t)(end - buf) + 4;
  if (memchr(buf, 0, head))
    return 400;
  char *line = strstr(buf, "\r\n");
  *line = 0;
  char version[16] = "";
  if (sscanf(buf, "%15s %255s %15s", r->method, r->path, version) < 2)
    return 400;
  c->http11 = r->http11 = !strcmp(version, "HTTP/1.1");
  end[2] = 0;
  // Extract Content-Type and X-Request-ID before qh_parse() mutates the header buffer in place.
  r->content_type = extract_header_value(line + 2, "Content-Type");
  r->request_id = extract_header_value(line + 2, "X-Request-ID");
  r->user_agent = extract_header_value(line + 2, "User-Agent");
  r->x_api_key = extract_header_value(line + 2, "x-api-key");
  qh_headers h;
  int status = qh_parse(&h, line + 2, MAX_BODY);
  if (status)
    return status;
  r->authorization = copy_field(h.authorization, &status);
  r->host = copy_field(h.host, &status);
  r->origin = copy_field(h.origin, &status);
  r->length = h.length;
  r->chunked = h.chunked;
  r->expect_continue = h.expect_continue;
  // What came after the head is the start of the body.
  r->body_len = len - head;
  memmove(buf, buf + head, r->body_len);
  r->unread = r->chunked || r->body_len < r->length;
  return status;
}

int read_body(connection *c, request *r) {
  if (r->expect_continue && send_all(c, "HTTP/1.1 100 Continue\r\n\r\n", 25))
    return -1;
  // Keep one allocation. A chunk decoder tracks wire offsets separately
  // from decoded bytes, so a short read never replays completed chunks.
  size_t cap = MAX_HEADER, got = r->body_len, want = r->length;
  qh_chunks chunks = {0};
  for (;;) {
    if (r->chunked) {
      int status = qh_decode(&chunks, r->body, got, MAX_BODY);
      if (status != QH_MORE) {
        if (status)
          return status;
        want = chunks.decoded;
        break;
      }
    } else if (got >= want) {
      break;
    }
    if ((!r->chunked && want > cap) || got == cap) {
      if (cap >= MAX_BODY)
        return 413;
      cap = r->chunked ? cap * 2 : want;
      char *grown = realloc(r->body, cap + 1);
      if (!grown)
        return 500;
      r->body = grown;
    }
    ssize_t n = receive(c, r->body + got, (r->chunked ? cap : want) - got);
    if (n <= 0)
      return n ? 408 : -1;
    got += (size_t)n;
  }
  r->body[want] = 0;
  r->body_len = want;
  r->unread = 0;
  return 0;
}

void drain(connection *c, const request *r) {
  if (!r->unread || c->broken || shutdown(c->fd, SHUT_WR))
    return;
  char data[65536];
  double until = now() + 2;
  do
    c->deadline = until;
  while (receive(c, data, sizeof data) > 0);
}

void request_free(request *r) {
  free(r->authorization);
  free(r->x_api_key);
  free(r->content_type);
  free(r->request_id);
  free(r->user_agent);
  free(r->host);
  free(r->origin);
  free(r->body);
}

void open_stream(connection *c) {
  if (c->sse)
    return;
  char head[1024];
  int n = snprintf(head, sizeof head,
                   "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                   "Cache-Control: no-cache\r\n%sConnection: close\r\n\r\n", c->cors);
  c->answered = 1;
  send_all(c, head, (size_t)n);
  c->sse = 1;
}

// json_dumps returns NULL for a NULL event and for text that is not UTF-8. A
// reply with a hole in it would look complete, so the stream ends there.
void send_event(connection *c, json_t *event) {
  char *text = event ? json_dumps(event, JSON_COMPACT) : NULL;
  json_decref(event);
  size_t len = text ? strlen(text) : 0;
  char *line = text ? malloc(len + 9) : NULL;
  if (line) {
    memcpy(line, "data: ", 6);
    memcpy(line + 6, text, len);
    memcpy(line + 6 + len, "\n\n", 3);
    send_all(c, line, len + 8);
  } else {
    respond_error(c, 500, "server_error", NULL, "the reply could not be written as JSON");
    c->broken = 1;
  }
  free(line);
  free(text);
}

static int hex_val(char c) {
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F')
    return 10 + (c - 'A');
  return -1;
}

void url_decode(const char *src, char *dst, size_t size) {
  size_t out = 0;
  for (; *src && out + 1 < size; ++src) {
    if (*src == '%' && src[1] && src[2]) {
      int hi = hex_val(src[1]), lo = hex_val(src[2]);
      if (hi >= 0 && lo >= 0 && (hi || lo)) {
        dst[out++] = (char)((hi << 4) | lo);
        src += 2;
        continue;
      }
    }
    dst[out++] = *src;
  }
  dst[out] = 0;
}

