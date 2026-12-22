// The connection threads of quench-server. Each connection is served on its
// own thread, so a request that waits for the generation lane, or holds it,
// never keeps another connection (a health check, the catalog, the queue
// status, a media lane) from being read.
//
// The threads are limited. A client that connects and says nothing, or sends
// its request a byte at a time, keeps its thread only until another client
// needs one: at the limit the request that has been silent longest is dropped.
#ifndef QUENCH_SERVER_CONNECTIONS_H
#define QUENCH_SERVER_CONNECTIONS_H

#include <pthread.h>
#include <stdatomic.h>

typedef struct sc_pool sc_pool;

// A served connection. While its request is arriving it can be dropped.
typedef struct sc_place {
  sc_pool *pool;
  int fd, dropped;
  atomic_llong heard; // when the client last sent something, in milliseconds
  struct sc_place *next, **link; // among the arriving ones, else link is NULL
} sc_place;

struct sc_pool {
  // Serves one connection, which the pool closes. place is NULL on the
  // accepting thread, which serves a connection itself when every thread is
  // answering a request or none can start: nothing else is accepted meanwhile.
  void (*serve)(void *context, int fd, sc_place *place);
  void *context;
  unsigned limit;
  // Private.
  pthread_mutex_t lock;
  unsigned busy;
  sc_place *arriving;
};

// Fill in serve, context and limit first. Returns 0, or -1.
int sc_init(sc_pool *pool);
// Serves connections until the listener fails. Several threads may accept.
void sc_accept(sc_pool *pool, int listener);
// The client sent something.
void sc_heard(sc_place *place);
// The whole request is here, so the connection is no longer dropped. Returns
// 0, or -1 when it already was.
int sc_arrived(sc_place *place);
// Connections being served on threads of their own.
unsigned sc_busy(sc_pool *pool);

#endif
