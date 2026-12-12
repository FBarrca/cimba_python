/* Reclaim spawned processes only once scheduled wakeups can no longer reach them. */
#include <math.h>
#include <stdlib.h>

#include "cimba.h"
#include "cmi_memregistry.h"
#include "cmi_memutils.h"
#include "cmi_slist.h"
#include "nbshim.h"
#include "retirement.h"

/* A finished spawned process whose struct is freed once the clock has moved
 * on. */
typedef struct retired_process {
    struct cmb_process *process;
    double time;
} retired_process;

/*
 * Retiring spawned processes. The engine's process exit and destroy make sure
 * no pending event can still reach the process by sweeping the whole event
 * queue for it, nine times over its lifetime. With one process per entity in
 * flight that queue holds an event per live process, so each exit costs time
 * linear in the live processes and a trial quadratic time (#27). The engine
 * stays unmodified; spawned processes avoid both sweeps where they can be
 * shown to find nothing:
 *
 * - Every wakeup the sweeps look for (interrupt, resume, preempt, and the
 *   process, event, condition and resource grant wakeups) is scheduled at the
 *   time it is scheduled from, so it runs before the clock moves on. A struct
 *   that is only freed once the clock has passed its retirement can't be
 *   reached by any of them, so it is freed without the destroy sweeps. Until
 *   then such a wakeup finds a finished process, which every handler checks.
 * - The exit sweeps cancel pending interrupts, resumes and preempts. Model
 *   code schedules these only through cpy_process_interrupt and
 *   cpy_process_resume, which note the time. A process that finishes holding
 *   nothing, waiting for nothing and awaited by none, when none was
 *   scheduled at this time, has none pending: it ends its coroutine directly.
 *   Any other exit goes through cmb_process_exit as before.
 */

void cpy_process_interrupt(void *pp, const int64_t sig, const int64_t pri)
{
    cpy_models *models = cpy_current_models();
    if (models != NULL) models->signalled_at = cmb_time();
    cmb_process_interrupt(pp, sig, pri);
}

void cpy_process_resume(void *pp, const int64_t sig)
{
    cpy_models *models = cpy_current_models();
    if (models != NULL) models->signalled_at = cmb_time();
    cmb_process_resume(pp, sig);
}

/* cmb_process_destroy without its sweeps: only for a struct no event can reach */
static void free_retired(struct cmb_process *process)
{
    cmi_memregistry_remove(&(process->destroy));
    cmi_free(process);
}

/* Free the retired processes no event can reach any more: those of earlier times */
static void free_retired_before(cpy_models *models, const double time)
{
    while (models->retired_count > 0u) {
        retired_process *oldest = &models->retired[models->retired_head];
        if (!(oldest->time < time)) break;
        free_retired(oldest->process);
        models->retired_head = (models->retired_head + 1u) %
                                  models->retired_capacity;
        models->retired_count--;
    }
}

static void keep_retired(cpy_models *models, struct cmb_process *process)
{
    if (models->retired_count == models->retired_capacity) {
        const uint64_t capacity = models->retired_capacity ?
                                  2u * models->retired_capacity : 64u;
        retired_process *ring = malloc(capacity * sizeof(*ring));
        if (ring == NULL) cimba_trial_abandon();
        for (uint64_t i = 0u; i < models->retired_count; ++i)
            ring[i] = models->retired[(models->retired_head + i) %
                                         models->retired_capacity];
        free(models->retired);
        models->retired = ring;
        models->retired_head = 0u;
        models->retired_capacity = capacity;
    }
    const uint64_t tail = (models->retired_head + models->retired_count) %
                          models->retired_capacity;
    models->retired[tail] = (retired_process){ process, cmb_time() };
    models->retired_count++;
}

/* At trial end nothing runs any more; on abandonment the engine's registry
 * frees the structs, so only the ring goes. */
void cpy_retired_clear(cpy_models *models, cpy_cleanup how)
{
    if (how == CPY_COMPLETED) free_retired_before(models, INFINITY);
    free(models->retired);
    models->retired = NULL;
    models->retired_count = 0u;
}

void cpy_retire_process(void *subject, void *object)
{
    struct cmb_process *process = subject;
    struct cmb_process **slot = object;
    if (*slot == NULL) return;
    /* An event runs on the dispatcher stack, after the process has exited.
     * Model records remain alive for references and end hooks; their finished
     * process stacks can return to the engine's pool immediately. */
    if (cmb_process_status(process) == CMB_PROCESS_RUNNING) return;
    cpy_models *models = cpy_current_models();
    cmb_process_terminate(process);
    free_retired_before(models, cmb_time());
    keep_retired(models, process);
    *slot = NULL;
}

/* Whether the current process can end without cmb_process_exit: when it holds
 * no models, awaits nothing, has no waiters and no signal is pending at this
 * instant, all cmb_process_exit would do is sweep the event queue for wakeups
 * there are none of. */
bool cpy_exits_without_sweep(const struct cmb_process *process)
{
    return cmi_slist_is_empty(&(process->resources)) &&
        cmi_slist_is_empty(&(process->awaits)) &&
        cmi_slist_is_empty(&(process->waiters)) &&
        cpy_current_models()->signalled_at < cmb_time();
}
