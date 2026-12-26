/*
 * turn.h - whose turn it is at a cb.Resource.
 *
 * The engine grants a waiting process by taking it off the guard's queue and
 * scheduling its wakeup at the current time. Until that wakeup runs, the units
 * it was granted look free. The engine's own classes make every newcomer wait
 * until then. A Resource has ranked requests and hands out several units, so
 * it needs to know who was granted how much. A turn records that:
 *
 * - A request may only take what no request ahead of it needs. Those ahead are
 *   the ones of higher rank and, at equal rank, the ones made earlier, whether
 *   they are still queued or granted and about to wake.
 * - A granted request reserves the amount it wants from its grant until it
 *   resumes. If it leaves instead (interrupted, timed out or stopped), the
 *   next request in line gets the opportunity.
 *
 * A request of strictly higher rank may still take units reserved for a lower
 * one, which then waits again at its original place.
 *
 * The turn lives on the waiting process's stack and queues in the guard's own
 * hashheap, as an ordinary guarded wait.
 */

#ifndef CIMBA_PY_TURN_H
#define CIMBA_PY_TURN_H

#include <stdbool.h>
#include <stdint.h>

#include "cmb_process.h"
#include "cmb_resourceguard.h"

/* The units a guard has to give right now, reserved ones included */
typedef uint64_t (cpy_units_func)(const struct cmi_resourcebase *rbp);

struct cpy_turn {
    bool fixed;                 /* Explicit rank, not the process priority */
    int64_t rank;               /* The explicit rank, if fixed */
    struct cmb_process *process;    /* NULL outside any process */
    cpy_units_func *units;
    uint64_t want;              /* What it reserves once granted */
    /* Its place in line, kept across the waits of one call */
    uint64_t seq;               /* 0 until the first wait */
    uint64_t episode;           /* Waits so far, giving each its own key */
    uint64_t key;               /* The current wait's key */
    struct cmb_resourceguard *guard;    /* Where it waits, or was granted */
    bool granted;               /* From the grant until the process resumes */
    struct cpy_turn *next_granted;
};

/* A turn of the calling process, ranked by its priority unless fixed */
struct cpy_turn cpy_turn_make(cpy_units_func *units, bool fixed, int64_t rank);

int64_t cpy_turn_rank(const struct cpy_turn *tp);

/* How many of the guard's units this turn may take now. Outside any process,
 * where nothing can wait, all of them. */
uint64_t cpy_turn_free(const struct cpy_turn *tp,
                       const struct cmb_resourceguard *rgp);

/* Waits at the turn's place until the guard grants it. Returns the signal
 * that ended the wait; on success, look again at cpy_turn_free. */
int64_t cpy_turn_wait(struct cpy_turn *tp, struct cmb_resourceguard *rgp);

/* The pieces of cpy_turn_wait, for a request that waits at several guards.
 * Enter each guard with one key; ring once queued; resume after yielding. */
void cpy_turn_next_key(struct cpy_turn *tp);
void cpy_turn_enter(struct cpy_turn *tp, struct cmb_resourceguard *rgp,
                    cmb_resourceguard_demand_func *demand);
void cpy_turn_ring(const struct cpy_turn *tp, struct cmb_resourceguard *rgp);
void cpy_turn_grant(struct cpy_turn *tp, struct cmb_resourceguard *rgp);
bool cpy_turn_resume(struct cpy_turn *tp);

/* Forgets the grants of an abandoned trial, whose stacks are gone */
void cpy_turns_reset(void);

#endif
