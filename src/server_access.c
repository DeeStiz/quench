// The Origin and Host rules of quench-server (server_access.h).
#include "server_access.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>

// The length of the name in "name[:port]", brackets included, or 0 when the
// text is not that.
static size_t name_length(const char *host) {
  size_t n = strcspn(host, ":");
  if (*host == '[') {
    const char *end = strchr(host, ']');
    n = end ? (size_t)(end + 1 - host) : 0;
  }
  const char *port = host + n;
  if (!*port)
    return n;
  size_t digits = strspn(port + 1, "0123456789");
  return *port == ':' && digits <= 5 && !port[1 + digits] ? n : 0;
}

static int same_name(const char *host, size_t n, const char *name) {
  return strlen(name) == n && !strncasecmp(host, name, n);
}

// The host[:port] of an origin, or NULL.
static const char *authority(const char *origin) {
  const char *p = strstr(origin, "://");
  return p ? p + 3 : NULL;
}

int sa_allow(sa_rules *r, const char *origin) {
  const char *host = authority(origin);
  if (!host || r->count == SA_MAX_ORIGINS || strlen(origin) >= SA_ORIGIN_SIZE ||
      !isalpha((unsigned char)*origin))
    return -1;
  for (const char *p = origin; p < host - 3; ++p)
    if (!isalnum((unsigned char)*p) && !strchr("+-.", *p))
      return -1;
  // A path, a user name or a wildcard is not part of an origin.
  for (const char *p = host; *p; ++p)
    if (!isalnum((unsigned char)*p) && !strchr("-._~:[]", *p))
      return -1;
  size_t n = name_length(host);
  if (!n)
    return -1;
  // Browsers leave out the scheme's usual port.
  const char *port = host + n;
  size_t len = strlen(origin);
  if ((!strncasecmp(origin, "http://", 7) && !strcmp(port, ":80")) ||
      (!strncasecmp(origin, "https://", 8) && !strcmp(port, ":443")))
    len = (size_t)(port - origin);
  snprintf(r->origins[r->count++], SA_ORIGIN_SIZE, "%.*s", (int)len, origin);
  return 0;
}

// 1 for a loopback name and the address the server listens on.
static int own_name(const sa_rules *r, const char *host, size_t n, const char *local) {
  if (same_name(host, n, "localhost") || same_name(host, n, "[::1]") || same_name(host, n, r->bind) ||
      (!strcmp(r->bind, "0.0.0.0") && local && same_name(host, n, local)))
    return 1;
  char name[INET_ADDRSTRLEN];
  struct in_addr address;
  if (n >= sizeof name)
    return 0;
  memcpy(name, host, n);
  name[n] = 0;
  return inet_pton(AF_INET, name, &address) == 1 && ntohl(address.s_addr) >> 24 == 127;
}

sa_answer sa_check(const sa_rules *r, const char *host, const char *origin,
                   const char *local) {
  size_t n = host ? name_length(host) : 0;
  int own = n && own_name(r, host, n, local), known = own || !host, page = !origin;
  for (unsigned i = 0; i < r->count; ++i) {
    const char *allowed = authority(r->origins[i]);
    known |= n && name_length(allowed) == n && !strncasecmp(host, allowed, n);
    page |= origin && !strcasecmp(origin, r->origins[i]);
  }
  if (!known)
    return SA_HOST_REFUSED;
  if (own && origin && (!strncasecmp(origin, "http://", 7) || !strncasecmp(origin, "https://", 8)))
    page |= !strcasecmp(authority(origin), host);
  return page ? SA_OK : SA_ORIGIN_REFUSED;
}
