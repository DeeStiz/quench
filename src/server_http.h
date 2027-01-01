// HTTP framing and responses for quench-server: one request per connection,
// read in two steps so that access is checked before the body is received.
#ifndef QUENCH_SERVER_HTTP_H
#define QUENCH_SERVER_HTTP_H

#include "server_access.h"
#include "server_connections.h"

#include <jansson.h>
#include <stdatomic.h>
#include <stddef.h>

enum {
  MAX_HEADER = 65536,
  MAX_BODY = 256 << 20,
  // Seconds a request has to arrive, plus one for every READ_RATE bytes of it,
  // and the longest it may pause. READ_BUSY_S is for the accepting thread,
  // where reading one request keeps every new client waiting.
  READ_S = 60,
  READ_BUSY_S = 5,
  READ_RATE = 16384,
  STALL_S = 5,
  STALL_TOTAL_S = 20,
};

typedef struct {
  int fd;
  int broken; // socket error or failed write
  int sse;    // the event-stream head is out: an error follows as an event
  int probed; // client_left already wrote to see whether its client is there
  int http11; // the client takes interim responses
  int answered; // the final status line is out: no interim response may follow
  // Set while the request holds the engine (hold_engine): the longest wait for
  // a client that does not read, and what is left for all of them. 0: writes
  // wait for the socket's own timeout.
  double stall_s, stall_left;
  int stalled; // broken because the client did not read
  int anthropic; // emit Anthropic error / SSE framing (/v1/messages)
  // The /v1/responses request that this connection answers, else NULL.
  const struct qr_request *responses;
  unsigned retry_after; // seconds, for the Retry-After of a refusal
  int profile;
  double send_s;
  sc_place *place; // its thread, or NULL on the accepting thread
  double read_s;   // READ_S or READ_BUSY_S
  double deadline; // when the rest of the request is due
  // Response headers that let an allowed web page read the answer, else "".
  char cors[SA_ORIGIN_SIZE + 64];
} connection;

typedef struct {
  char method[16], path[256];
  char *authorization;
  char *x_api_key;
  char *content_type;
  char *request_id;
  char *user_agent;
  char *host, *origin;
  int http11; // the request line says HTTP/1.1: interim responses are allowed
  size_t length; // Content-Length
  int chunked, expect_continue;
  int unread; // the client may still be sending the body
  char *body;
  size_t body_len;
} request;

int send_all(connection *c, const char *data, size_t len);
int gone(connection *c);
// Set while the server stops (--save-conversations): every client then counts
// as gone, so a running request ends at its next token or chunk.
extern atomic_int server_stopping;
// Whether the client left, for a request that has written nothing yet. An end
// of input is either a client that closed only its write side and still reads
// (RFC 9112 section 9.6) or one that left; they look the same until the server
// writes. Asks once: the first ignores an interim response (or a comment on an
// open event stream), the second answers with a reset, which this call sees
// after waiting for its round trip, or a later call without wait.
int client_left(connection *c, int wait);
// From here on a client that does not read is given up after STALL_S, or
// STALL_TOTAL_S in all, because every other request waits for the engine.
void hold_engine(connection *c);
const char *status_text(int status);
void respond(connection *c, int status, const char *type, const char *body,
             size_t len);
void respond_json(connection *c, int status, json_t *body);
void respond_error(connection *c, int status, const char *type,
                   const char *code, const char *message);
// A 400 about one field of the request.
void respond_refusal(connection *c, const char *param, const char *message);
// The answer to a browser that asks whether a page may send its request.
void respond_preflight(connection *c);

// Reads the request line and the headers. Returns 0, an HTTP error status, or
// -1 for a client that left or said nothing. request_free owns any allocated
// fields, including on failure.
int read_head(connection *c, request *r);
// Reads the body, for a request the server is going to answer. As read_head.
int read_body(connection *c, request *r);
// Call after answering a request whose body was not read: closing a socket
// with unread bytes resets it, and the client can lose the answer.
void drain(connection *c, const request *r);
void request_free(request *r);
// The web page of this request may read the answer.
void allow_page(connection *c, const char *origin);

void open_stream(connection *c);
// Sends one event of an open stream and releases it.
void send_event(connection *c, json_t *event);
void url_decode(const char *src, char *dst, size_t size);

#endif
