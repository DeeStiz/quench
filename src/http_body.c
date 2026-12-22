#include "http_body.h"

#include <string.h>
#include <strings.h>

// Parse the decimal Content-Length or a hexadecimal chunk size.
static int parse_size(const char *begin, const char *end, unsigned base,
                      size_t limit, size_t *size) {
  size_t n = 0;
  const char *p = begin;
  for (; p < end; ++p) {
    unsigned char c = (unsigned char)*p;
    unsigned digit;
    if (c >= '0' && c <= '9')
      digit = c - '0';
    else if (base == 16 && c >= 'a' && c <= 'f')
      digit = c - 'a' + 10;
    else if (base == 16 && c >= 'A' && c <= 'F')
      digit = c - 'A' + 10;
    else
      break;
    if (digit > limit || n > (limit - digit) / base)
      return 413;
    n = n * base + digit;
  }
  if (p == begin)
    return 400;
  while (p < end && (*p == ' ' || *p == '\t'))
    ++p;
  // Ignore chunk extensions. They cannot change the size of the body.
  if (p < end && !(base == 16 && *p == ';'))
    return 400;
  *size = n;
  return 0;
}

int qh_parse(qh_headers *out, char *fields, size_t limit) {
  *out = (qh_headers){0};
  int has_length = 0;
  while (*fields) {
    char *line = fields;
    char *end = strstr(line, "\r\n");
    if (!end)
      return 400;
    *end = 0;
    fields = end + 2;
    char *v = strchr(line, ':');
    if (!v || v == line)
      return 400;
    *v++ = 0;
    if (strpbrk(line, " \t\r\n"))
      return 400;
    while (*v == ' ' || *v == '\t')
      ++v;
    while (end > v && (end[-1] == ' ' || end[-1] == '\t'))
      *--end = 0;
    if (!strcasecmp(line, "Content-Length")) {
      size_t n;
      int status = parse_size(v, end, 10, limit, &n);
      if (status)
        return status;
      if (has_length && out->length != n)
        return 400;
      has_length = 1;
      out->length = n;
    } else if (!strcasecmp(line, "Transfer-Encoding")) {
      if (out->chunked || strcasecmp(v, "chunked"))
        return 400;
      out->chunked = 1;
    } else if (!strcasecmp(line, "Expect")) {
      out->expect_continue = !strcasecmp(v, "100-continue");
    } else if (!strcasecmp(line, "Authorization") && !out->authorization) {
      out->authorization = v;
    } else if (!strcasecmp(line, "Host") || !strcasecmp(line, "Origin")) {
      const char **field = strcasecmp(line, "Host") ? &out->origin : &out->host;
      if (*field)
        return 400;
      *field = v;
    }
  }
  return out->chunked && has_length ? 400 : 0;
}

// RFC 9112 section 7.1. Consume each size line and payload once, even
// when a read ends between CR and LF or in the middle of a large chunk.
int qh_decode(qh_chunks *s, char *buf, size_t received, size_t limit) {
  if (received > limit)
    return 413;
  while (s->pos < received) {
    if (s->remaining) {
      size_t have = received - s->pos;
      if (have < s->remaining || have - s->remaining < 2)
        return QH_MORE;
      size_t end = s->pos + s->remaining;
      if (buf[end] != '\r' || buf[end + 1] != '\n')
        return 400;
      memmove(buf + s->decoded, buf + s->pos, s->remaining);
      s->decoded += s->remaining;
      s->remaining = 0;
      s->scanned = s->pos = end + 2;
      continue;
    }
    char *lf = memchr(buf + s->scanned, '\n', received - s->scanned);
    if (!lf) {
      s->scanned = received;
      return QH_MORE;
    }
    char *line = buf + s->pos;
    if (lf == line || lf[-1] != '\r')
      return 400;
    s->scanned = s->pos = (size_t)(lf - buf) + 1;
    if (s->trailers) {
      if (line == lf - 1)
        return QH_DONE;
      continue;
    }
    int error = parse_size(line, lf - 1, 16, limit - s->pos, &s->remaining);
    if (error)
      return error;
    if (!s->remaining)
      s->trailers = 1;
  }
  return QH_MORE;
}
