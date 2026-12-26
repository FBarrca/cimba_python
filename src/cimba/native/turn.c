/* Whose turn it is at a resource guard. See turn.h. */
#include "cimba.h"
#include "cmi_hashheap.h"
#include "cmi_holdable.h"
#include "cmi_memutils.h"
#include "cmi_process.h"
#include "turn.h"

/* Keys carry the top bit, so they never collide with the engine's own guard
 * keys. The middle bits are the request's sequence number, so equal ranks are
 * served in the order the requests were made. The low bits
 * count the waits of one call: each has a fresh key, so the engine discards a
 * stale grant from an earlier one. */
#define KEY_TAG (UINT64_C(1) << 63)
#define EPISODE_BITS 20u
#define EPISODE_MAX ((UINT64_C(1) << EPISODE_BITS) - 1u)
#define SEQ_MASK ((UINT64_C(1) << (63u - EPISODE_BITS)) - 1u)

/* Request sequence numbers, shared by every guard of the thread */
static CMB_THREAD_LOCAL uint64_t request_seq = 0u;

/* Turns granted at this instant whose processes have yet to resume */
static CMB_THREAD_LOCAL struct cpy_turn *granted = NULL;

static inline struct cmi_hashheap *queue_of(struct cmb_resourceguard *rgp)
{
    return &(rgp->priority_queue);
}

/* ---------------------------------------------------------------------------
 * Grants
 */

static void unlink_granted(struct cpy_turn *tp)
{
    struct cpy_turn **link = &granted;
    while (*link != NULL && *link != tp) link = &((*link)->next_granted);
    if (*link != NULL) *link = tp->next_granted;
    tp->next_granted = NULL;
    tp->granted = false;
}

/* The engine ejects a process that was stopped before its grant woke it. Its
 * stack is still there. Pass the opportunity on. */
static void drop_granted(struct cmi_holdable *hrp, const struct cmb_process *pp)
{
    (void)hrp;
    struct cpy_turn *tp = granted;
    while (tp != NULL && tp->process != pp) tp = tp->next_granted;
    if (tp == NULL) return;
    unlink_granted(tp);
    (void)cmb_resourceguard_signal(tp->guard);
}

/* cpy_turn_rank reads the process priority, so there is nothing to update */
static void reprio_granted(struct cmi_holdable *hrp, const struct cmb_process *pp,
                           const int64_t priority)
{
    (void)hrp;
    (void)pp;
    (void)priority;
}

/* Tags a process while it has a grant, so the engine reports its end */
static struct cmi_holdable grant_tag = {
    .drop = drop_granted, .reprio = reprio_granted,
};

void cpy_turn_grant(struct cpy_turn *tp, struct cmb_resourceguard *rgp)
{
    tp->guard = rgp;
    tp->granted = true;
    tp->next_granted = granted;
    granted = tp;
    struct cmi_process_holdable *ph = cmi_mempool_alloc(&cmi_process_holdabletags);
    ph->res = &grant_tag;
    cmi_slist_push(&(tp->process->resources), &(ph->listhead));
}

/* Ends the reservation. Returns whether there was one. */
bool cpy_turn_resume(struct cpy_turn *tp)
{
    if (!tp->granted) return false;
    /* The guard counts its grants until they resume. If the engine cancelled
     * the wait, it has also removed the awaitable and counted the grant out. */
    const struct cmi_process_awaitable *awp =
        cmi_process_guard_awaitable(tp->process, tp->guard);
    if (awp != NULL && awp->granted) tp->guard->in_flight--;
    unlink_granted(tp);
    (void)cmi_process_remove_holdable(tp->process, &grant_tag);
    return true;
}

void cpy_turns_reset(void)
{
    granted = NULL;
}

/* ---------------------------------------------------------------------------
 * Order
 */

struct cpy_turn cpy_turn_make(cpy_units_func *units, const bool fixed,
                              const int64_t rank)
{
    return (struct cpy_turn){
        .fixed = fixed, .rank = rank, .process = cmb_process_current(),
        .units = units, .want = 1u,
    };
}

int64_t cpy_turn_rank(const struct cpy_turn *tp)
{
    return tp->fixed ? tp->rank : cmb_process_priority(tp->process);
}

/* Whether a request of this rank and key goes before the turn. One that has
 * not waited yet comes after every other of its rank. */
static inline bool ahead(const int64_t rank, const uint64_t key,
                         const struct cpy_turn *tp)
{
    const int64_t own = cpy_turn_rank(tp);
    if (rank != own) return rank > own;
    return tp->seq == 0u || key < tp->key;
}

uint64_t cpy_turn_free(const struct cpy_turn *tp,
                       const struct cmb_resourceguard *rgp)
{
    uint64_t units = tp->units(rgp->guarded_resource);
    if (units == 0u || tp->process == NULL) return units;

    const struct cmi_hashheap *qp = &(rgp->priority_queue);
    if (!cmi_hashheap_is_empty(qp)
            && ahead(cmi_hashheap_peek_irank(qp), qp->heap[1].hash_key, tp))
        return 0u;

    for (const struct cpy_turn *gp = granted; gp != NULL; gp = gp->next_granted) {
        if (gp == tp || gp->guard != rgp
                || !ahead(cpy_turn_rank(gp), gp->key, tp))
            continue;
        if (gp->want >= units) return 0u;
        units -= gp->want;
    }
    return units;
}

/* ---------------------------------------------------------------------------
 * Waiting
 */

void cpy_turn_next_key(struct cpy_turn *tp)
{
    if (tp->seq == 0u) {
        request_seq = (request_seq + 1u) & SEQ_MASK;
        if (request_seq == 0u) request_seq = 1u;
        tp->seq = request_seq;
        tp->episode = 0u;
    }
    else if (tp->episode < EPISODE_MAX) {
        tp->episode++;
    }
    tp->key = KEY_TAG | (tp->seq << EPISODE_BITS) | tp->episode;
}

void cpy_turn_enter(struct cpy_turn *tp, struct cmb_resourceguard *rgp,
                    cmb_resourceguard_demand_func *demand)
{
    /* Equal ranks are served by this number, passed in the bits of a double */
    double place;
    (void)cmi_memcpy(&place, &(tp->seq), sizeof place);
    (void)cmi_hashheap_enqueue(queue_of(rgp), tp->process, (void *)demand, tp,
                               NULL, tp->key, place, cpy_turn_rank(tp));
    struct cmi_process_awaitable *awp = cmi_process_add_awaitable(
        tp->process, CMI_PROCESS_AWAITABLE_RESOURCE, rgp);
    awp->await_key = tp->key;
}

/* A request that queues behind units nobody has been granted would wait for a
 * signal that has already been given, so give it again. */
void cpy_turn_ring(const struct cpy_turn *tp, struct cmb_resourceguard *rgp)
{
    if (tp->units(rgp->guarded_resource) == 0u) return;
    for (const struct cpy_turn *gp = granted; gp != NULL; gp = gp->next_granted)
        if (gp->guard == rgp) return;
    (void)cmb_resourceguard_signal(rgp);
}

/* The guard calls this for the front of its queue, and on true takes it off
 * the queue and schedules its wakeup. */
static bool grant_if_free(const struct cmi_resourcebase *rbp,
                          const struct cmb_process *pp, const void *ctx)
{
    (void)rbp;
    (void)pp;
    struct cpy_turn *tp = (struct cpy_turn *)ctx;
    if (cpy_turn_free(tp, tp->guard) == 0u) return false;
    cpy_turn_grant(tp, tp->guard);
    return true;
}

int64_t cpy_turn_wait(struct cpy_turn *tp, struct cmb_resourceguard *rgp)
{
    tp->guard = rgp;
    cpy_turn_next_key(tp);
    cpy_turn_enter(tp, rgp, grant_if_free);
    cpy_turn_ring(tp, rgp);

    const int64_t sig = cmb_process_yield();

    const bool had_grant = cpy_turn_resume(tp);
    (void)cmi_process_remove_awaitable(tp->process,
                                       CMI_PROCESS_AWAITABLE_RESOURCE, rgp);
    if (cmi_hashheap_is_enqueued(queue_of(rgp), tp->key)) {
        /* Resumed by a timer or a bare resume while still queued */
        (void)cmi_hashheap_cancel(queue_of(rgp), tp->key);
    }
    else if (sig != CMB_PROCESS_SUCCESS
             && (had_grant || sig != CMB_PROCESS_CANCELLED)) {
        /* Removed by an interrupt or preemption, or leaving after a grant:
         * pass the opportunity on */
        (void)cmb_resourceguard_signal(rgp);
    }
    return sig;
}
