// HTTP wire framing, responses, and URL decoding for quench-server.
#include "server_internal.h"
#include "api_anthropic.h"
#include "http_body.h"

#include <errno.h>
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

int send_all(connection *c, const char *data, size_t len) {
  while (len && !c->broken) {
    double start = c->profile ? now() : 0;
    ssize_t n = write(c->fd, data, len);
    if (c->profile)
      c->send_s += now() - start;
    if (n < 0 && errno == EINTR)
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

// A client may finish writing and still be reading the response (RFC 9112
// section 9.6). On Darwin even a write-half close reports POLLHUP. Check
// for resets between blocks and let send_all detect failed writes.
int gone(connection *c) {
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

const char *status_text(int status) {
  switch (status) {
  case 200: return "OK";
  case 204: return "No Content";
  case 400: return "Bad Request";
  case 401: return "Unauthorized";
  case 404: return "Not Found";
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
    send_all(c, "data: ", 6);
    send_all(c, body, len);
    send_all(c, "\n\n", 2);
    return;
  }
  char head[512], retry[48] = "";
  if (c->retry_after)
    snprintf(retry, sizeof retry, "Retry-After: %u\r\n", c->retry_after);
  int n = snprintf(head, sizeof head,
                   "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%s"
                   "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
                   status, status_text(status), type, len, retry);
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
  respond_json(c, status,
               json_pack("{s:{s:s,s:s,s:s?}}", "error", "message", message,
                         "type", type, "code", code));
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

// Reads one request. Returns 0, an HTTP error status, or -1 for a disconnect.
// request_free owns any allocated fields, including on failure.
int read_request(connection *c, request *r) {
  memset(r, 0, sizeof *r);
  size_t cap = MAX_HEADER, len = 0;
  char *buf = malloc(cap + 1);
  if (!buf)
    return 500;
  char *end = NULL;
  while (!end) {
    if (len == cap) {
      free(buf);
      return 413;
    }
    ssize_t n = read(c->fd, buf + len, cap - len);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0) {
      free(buf);
      return -1;
    }
    // Only the last three header bytes can start a split delimiter.
    char *scan = buf + (len > 3 ? len - 3 : 0);
    len += (size_t)n;
    buf[len] = 0;
    end = strstr(scan, "\r\n\r\n");
  }
  size_t head = (size_t)(end - buf) + 4;
  if (memchr(buf, 0, head)) {
    free(buf);
    return 400;
  }
  char *line = strstr(buf, "\r\n");
  *line = 0;
  char version[16] = "";
  if (sscanf(buf, "%15s %255s %15s", r->method, r->path, version) < 2) {
    free(buf);
    return 400;
  }
  r->http11 = !strcmp(version, "HTTP/1.1");
  end[2] = 0;
  // Extract Content-Type and X-Request-ID before qh_parse() mutates the header buffer in place.
  r->content_type = extract_header_value(line + 2, "Content-Type");
  r->request_id = extract_header_value(line + 2, "X-Request-ID");
  r->user_agent = extract_header_value(line + 2, "User-Agent");
  r->x_api_key = extract_header_value(line + 2, "x-api-key");
  qh_headers h;
  int status = qh_parse(&h, line + 2, MAX_BODY);
  if (!status && h.authorization && !(r->authorization = strdup(h.authorization)))
    status = 500;
  if (!status && h.expect_continue && send_all(c, "HTTP/1.1 100 Continue\r\n\r\n", 25))
    status = -1;
  if (status) {
    free(buf);
    return status;
  }

  // Keep one allocation. A chunk decoder tracks wire offsets separately
  // from decoded bytes, so a short read never replays completed chunks.
  size_t got = len - head, want = h.length;
  memmove(buf, buf + head, got);
  r->body = buf;
  qh_chunks chunks = {0};
  for (;;) {
    if (h.chunked) {
      status = qh_decode(&chunks, r->body, got, MAX_BODY);
      if (status != QH_MORE) {
        if (status)
          return status;
        want = chunks.decoded;
        break;
      }
    } else if (got >= want) {
      break;
    }
    if ((!h.chunked && want > cap) || got == cap) {
      if (cap >= MAX_BODY)
        return 413;
      cap = h.chunked ? cap * 2 : want;
      char *grown = realloc(r->body, cap + 1);
      if (!grown)
        return 500;
      r->body = grown;
    }
    ssize_t n = read(c->fd, r->body + got, (h.chunked ? cap : want) - got);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return -1;
    got += (size_t)n;
  }
  r->body[want] = 0;
  r->body_len = want;
  return 0;
}

void request_free(request *r) {
  free(r->authorization);
  free(r->x_api_key);
  free(r->content_type);
  free(r->request_id);
  free(r->user_agent);
  free(r->body);
}


void open_stream(connection *c) {
  static const char head[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                             "Cache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n"
                             "Connection: close\r\n\r\n";
  if (c->sse)
    return;
  send_all(c, head, sizeof head - 1);
  c->sse = 1;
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

