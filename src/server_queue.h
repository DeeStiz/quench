// Fair admission to quench-server's generation lane (docs/server.md, "Request
// queue"). One request holds the lane at a time; the rest wait here instead of
// contending for the lane coordinator's ticket, so they can be ordered fairly,
// bounded, timed out and cancelled.
//
// Default order: first come, first served within a client, round-robin across
// clients. A client joins the round behind every client already waiting; the
// client whose request is running rejoins it, behind them, when that request
// ends. So a client with many requests queued cannot keep another client's
// request waiting for more than one request per waiting client, and a client
// that waits is served after at most the clients ahead of it when it joined.
//
// Opt-in background requests yield to up to 16 foreground turns. When
// only those wait, leave a short idle interval for the next foreground
// tool result. With server preemption enabled, a running request yields
// between verification blocks via sq_should_yield/sq_yield and resumes later.
//
// sq_queue is the scheduler alone: no threads, no clock (the caller passes
// the time), no engine. sq_gate wraps it for the server's connection threads.
#ifndef QUENCH_SERVER_QUEUE_H
#define QUENCH_SERVER_QUEUE_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

enum {
  SQ_MAX_WAITING = 256, // each waiting request holds a thread and its body
  SQ_LABEL = 64,
};

typedef enum {
  SQ_RUN = 0, // the request holds the lane
  SQ_WAIT,    // queued (sq_submit or sq_defer)
  SQ_FULL,    // the queue is at its depth limit: not queued
  SQ_TIMEOUT, // waited longer than allowed: removed
  SQ_GONE,    // the caller gave up (its client left): removed
} sq_result;

typedef struct {
  uint64_t ticket; // 0: none
  uint64_t client;
  uint64_t model_key; // 0: any/active model; nonzero: slot or discovered hash
  unsigned yields; // foreground starts left before regaining ordinary priority
  int paused;      // 1 while yielded and waiting to resume with turn state
  uint64_t turn;   // the client's place in the round
  double since;    // when it started waiting, then when it started running
  char label[SQ_LABEL];
} sq_request;

typedef struct {
  double idle_until; // earliest dispatch of background work on an idle lane
  uint32_t max_waiting, waiting_count;
  sq_request waiting[SQ_MAX_WAITING]; // in arrival order
  sq_request running;                 // ticket 0 while the lane is free
  uint64_t next_ticket, next_turn;
  // Requests given the lane, refused at the depth limit, removed after
  // waiting too long, removed because their caller gave up, and preempted.
  uint64_t served, rejected, timed_out, cancelled, preemptions;
  double last_wait_s, longest_wait_s;
  double service_s; // recent time a request held the lane (moving average)
} sq_queue;

// max_waiting is clamped to SQ_MAX_WAITING; 0 queues nothing (a request
// either runs at once or is refused).
void sq_init(sq_queue *q, uint32_t max_waiting);
// A new request from client (label names it in logs and status). SQ_RUN: it
// holds the lane now. SQ_WAIT: it is queued under *ticket. SQ_FULL: refused.
sq_result sq_submit(sq_queue *q, uint64_t client, const char *label,
                    double now, uint64_t *ticket);
// Background requests still count toward the depth limit. Poll while
// waiting so the lane can start the next one after the idle interval.
sq_result sq_defer(sq_queue *q, uint64_t client, const char *label,
                   double now, uint64_t *ticket);
uint64_t sq_poll(sq_queue *q, double now);
// Whether this ticket holds the lane.
int sq_running(const sq_queue *q, uint64_t ticket);
// Waiting requests that run before this one if nothing else arrives or
// leaves (the running request is not counted).
uint32_t sq_ahead(const sq_queue *q, uint64_t ticket);
// Removes a waiting request (why: SQ_TIMEOUT or SQ_GONE). Returns 0 when the
// ticket is not waiting, which for a live ticket means it holds the lane.
int sq_abandon(sq_queue *q, uint64_t ticket, sq_result why);
// The running request ended. Returns the ticket that takes the lane, or 0.
uint64_t sq_finish(sq_queue *q, double now);
// The running request gives its turn up unrun (its client left): it counts
// as cancelled, not served, and does not enter the average behind
// sq_retry_after. Returns the ticket that takes the lane, or 0.
uint64_t sq_skip(sq_queue *q, double now);
// Returns 1 when the running ticket should pause and yield to the next waiter.
// Foreground requests yield to another client's foreground request on the same
// model after min_slice_s. Background requests yield to a same-model foreground
// request immediately.
int sq_should_yield(const sq_queue *q, uint64_t ticket, double now,
                    double min_slice_s);
// Moves the running ticket back into waiting[] (paused = 1), increments
// preemptions, and starts the next runnable waiter via sq_poll. Returns SQ_WAIT
// when yielded, or SQ_RUN when ticket does not hold the lane or waiting[] is full.
sq_result sq_yield(sq_queue *q, uint64_t ticket, double now);
// Updates the resolved model key for the running ticket (0 = match any).
void sq_set_model(sq_queue *q, uint64_t ticket, uint64_t model_key);
// Seconds a refused client should wait before retrying (1-60): about one
// recent request.
uint32_t sq_retry_after(const sq_queue *q);
// Clients with a request waiting.
uint32_t sq_clients(const sq_queue *q);

// The scheduling identity of an HTTP request, from what the server knows
// before it runs: the body's "user" when it is a nonempty string; otherwise
// the peer address, the bearer token and the User-Agent together (any may be
// NULL). label gets a printable form without the token.
uint64_t sq_client_id(const char *user, const char *authorization,
                      const char *user_agent, const char *peer, char *label,
                      size_t label_size);

// ---- Blocking gate -------------------------------------------------------

typedef struct {
  pthread_mutex_t mu;
  pthread_cond_t cv;
  sq_queue q;
} sq_gate;

// What a waiting request sees, and what sq_gate_enter reports.
typedef struct {
  uint64_t ticket;        // assigned ticket (0 when SQ_FULL)
  double wait_s;          // time queued so far (in total, on return)
  int turn;               // the request holds the lane: the last tick
  uint32_t ahead;         // waiting requests that run before it
  uint32_t waiting;       // waiting requests, this one included
  double running_s;       // how long the running request has held the lane
  uint32_t retry_after_s; // SQ_FULL and SQ_TIMEOUT
  char running[SQ_LABEL]; // the client holding the lane
} sq_pass;

typedef struct {
  uint64_t client;
  uint64_t model_key; // 0: match active; nonzero: slot or discovered hash
  const char *label;
  double max_wait_s; // 0: wait as long as it takes
  int background; // yield briefly to foreground requests on the same queue
  double poll_s;     // seconds between tick calls while waiting
  // Called without the lock once a request is queued, then about every
  // poll_s and once more when its turn comes. Nonzero abandons the request.
  int (*tick)(void *context, const sq_pass *state);
  void *context;
} sq_wait;

typedef struct {
  int running;
  double running_s;
  char running_client[SQ_LABEL];
  uint32_t waiting, paused, clients, max_waiting;
  uint64_t served, rejected, timed_out, cancelled, preemptions;
  double last_wait_s, longest_wait_s, service_s;
} sq_stats;

int sq_gate_init(sq_gate *g, uint32_t max_waiting);
void sq_gate_destroy(sq_gate *g);
// Blocks until the request holds the lane (SQ_RUN; pair with sq_gate_leave)
// or is refused or removed (SQ_FULL, SQ_TIMEOUT, SQ_GONE). pass may be NULL.
sq_result sq_gate_enter(sq_gate *g, const sq_wait *w, sq_pass *pass);
int sq_gate_should_yield(sq_gate *g, uint64_t ticket, double min_slice_s);
sq_result sq_gate_yield(sq_gate *g, const sq_wait *w, uint64_t ticket,
                        sq_pass *pass);
void sq_gate_set_model(sq_gate *g, uint64_t ticket, uint64_t model_key);
void sq_gate_leave(sq_gate *g);
void sq_gate_stats(sq_gate *g, sq_stats *out);

#endif
