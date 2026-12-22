// Which web pages and host names quench-server answers.
//
// Any page a browser opens can send requests to a server on the same Mac, and
// no API key is required by default. The browser names the page in the Origin
// header, so a page the user did not allow is refused. A hostile site can also
// point its own name at 127.0.0.1 (DNS rebinding): its requests then look like
// the page's own, but their Host header still holds that name, so a request
// addressed to a name the server does not go by is refused too. Tools that are
// not browsers send no Origin and a loopback Host.
#ifndef QUENCH_SERVER_ACCESS_H
#define QUENCH_SERVER_ACCESS_H

enum { SA_MAX_ORIGINS = 16, SA_ORIGIN_SIZE = 256 };

typedef struct {
  const char *bind;                             // --host
  char origins[SA_MAX_ORIGINS][SA_ORIGIN_SIZE]; // --allow-origin
  unsigned count;
} sa_rules;

// Allows a page's origin, SCHEME://HOST[:PORT], and requests addressed to that
// host. Returns 0, or -1 when it is no origin or SA_MAX_ORIGINS are allowed.
int sa_allow(sa_rules *r, const char *origin);

typedef enum { SA_OK, SA_HOST_REFUSED, SA_ORIGIN_REFUSED } sa_answer;

// Whether a request with these Host and Origin headers is answered. NULL is a
// header the request does not have.
//
// The host may be a loopback name, the --host address or an allowed origin's
// host, with any port. local is the address the client connected to, which
// stands for --host 0.0.0.0. The page may be an allowed one, or one that the
// request's own loopback name or address serves, as a proxy on this Mac does.
sa_answer sa_check(const sa_rules *r, const char *host, const char *origin,
                   const char *local);

#endif
