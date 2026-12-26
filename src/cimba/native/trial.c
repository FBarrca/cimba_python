/* Run one tree of static models and any models created by its callbacks. */
#include <math.h>
#include <setjmp.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "cimba.h"
#include "abi.h"
#include "capture.h"
#include "entities.h"
#include "inputs.h"
#include "models.h"
#include "nbshim.h"
#include "observers.h"
#include "turn.h"

typedef struct trial_resources {
    cpy_trial_header *header;
    const cpy_trial_descriptor *descriptor;
    void **entities;
    cpy_models models;
    cpy_observers observers;
    bool random_initialized;
    bool recording;
    bool failed;
    jmp_buf *stop;
} trial_resources;

/* A worker can abandon its current coroutine. Its bookkeeping must survive
 * the jump to the engine's cleanup handler. Reuse it for that worker's next
 * trial instead of allocating and freeing it for every short trial. */
static _Thread_local trial_resources *active_trial;

typedef struct worker_context {
    trial_resources trial;
    jmp_buf stop;
    const cpy_trial_descriptor *layout;
    void **entities;
    struct cmb_process **processes;
} worker_context;

static void *worker_init(uint64_t id, void *argument)
{
    (void)id;
    (void)argument;
    return calloc(1, sizeof(worker_context));
}

static void worker_exit(void *context)
{
    worker_context *worker = context;
    if (worker == NULL) return;
    free(worker->processes);
    free(worker->entities);
    free(worker);
}

/* The descriptor is immutable during a native batch. Every trial constructs
 * new entities and processes, overwriting these borrowed pointer tables. */
static bool worker_prepare(worker_context *worker, const cpy_trial_descriptor *layout)
{
    if (worker->layout == layout) return true;
    uint64_t count = 0;
    for (uint64_t i = 0; i < layout->process_count; ++i) {
        if (layout->processes[i].copies > UINT64_MAX - count) return false;
        count += layout->processes[i].copies;
    }
    worker->layout = NULL;
    free(worker->processes);
    free(worker->entities);
    worker->processes = count ? calloc(count, sizeof(*worker->processes)) : NULL;
    worker->entities = layout->entity_count ?
        calloc(layout->entity_count, sizeof(*worker->entities)) : NULL;
    if ((count && !worker->processes) || (layout->entity_count && !worker->entities))
        return false;
    worker->layout = layout;
    return true;
}

/* The bundled engine owns the worker threads. Install the hooks once, before
 * any caller can enter cpy_run, so concurrent calls never change live hooks. */
__attribute__((constructor))
static void register_worker_hooks(void)
{
    cimba_thread_hooks_set(worker_init, NULL, worker_exit);
}

cpy_models *cpy_current_models(void)
{
    return active_trial == NULL ? NULL : &active_trial->models;
}

_Noreturn void cpy_trial_fail(const char *reason)
{
    if (active_trial != NULL) {
        cpy_trial_header *header = active_trial->header;
        snprintf(header->failure.error, sizeof(header->failure.error), "%s", reason);
        active_trial->failed = true;
    }
    cimba_trial_abandon();
}

void cpy_reference_fail(const char *expected)
{
    char failure[160];
    snprintf(failure, sizeof failure, "a None reference was used as a %s model", expected);
    cpy_trial_fail(failure);
}

void cpy_array_index_fail(const char *label, int64_t index, int64_t length)
{
    char failure[192];
    if (length < 0)
        snprintf(failure, sizeof failure,
                 "%s[%lld]: the model was released, so its arrays are gone",
                 label, (long long)index);
    else
        snprintf(failure, sizeof failure, "%s[%lld]: index out of range for length %lld",
                 label, (long long)index, (long long)length);
    cpy_trial_fail(failure);
}

void cpy_end_trial(void)
{
    if (active_trial == NULL) cimba_trial_abandon();
    cmb_event_queue_clear();
    if (cmb_process_current() != NULL) cmb_process_exit(NULL);
    /* A scheduled event or lifecycle hook runs on the dispatcher stack.
     * Leave the entire callback, even when a nested function made the read.
     * Only dispatcher frames reach this jump. Processes exit above. */
#if defined(_WIN64) && defined(_M_X64)
    /* Do not ask the CRT to unwind through JIT-compiled frames. */
    ((_JUMP_BUFFER *)*active_trial->stop)->Frame = 0;
#endif
    longjmp(*active_trial->stop, 1);
}

static void clear_trial(trial_resources *trial, cpy_cleanup how)
{
    const cpy_trial_descriptor *descriptor = trial->descriptor;
    cpy_models_clear(&trial->models, how);
    if (trial->observers.relays)
        cpy_observers_clear(&trial->observers);
    if (how == CPY_COMPLETED) {
        if (descriptor->entity_count)
            cpy_entities_destroy(trial->entities, descriptor);
    } else {
        /* The engine registry will tear down all registered entities and the
         * event queue. A partially transferred capture still belongs to us. */
        cpy_capture_release(trial->header->capture, descriptor->entity_count);
        trial->header->capture = NULL;
    }
    if (descriptor->input_count)
        cpy_inputs_clear(trial->header, descriptor->inputs, descriptor->input_count);
    if (trial->random_initialized) {
        trial->random_initialized = false;
        cmb_random_terminate();
    }
}

static void abandoned_trial(void *argument)
{
    trial_resources *trial = argument;
    active_trial = NULL;
    cpy_trial_header *header = trial->header;
    const cpy_trial_descriptor *descriptor = trial->descriptor;
    if (!cpy_inputs_check(header, header, descriptor->inputs, descriptor->input_count)
            && !cpy_models_check_inputs(&trial->models)) {
        header->status = CPY_TRIAL_FAILED;
        if (!trial->failed)
            snprintf(header->failure.error, sizeof(header->failure.error),
                     "native trial aborted");
    }
    clear_trial(trial, CPY_ABANDONED);
}

static void record_start(void *subject, void *object)
{
    (void)object;
    trial_resources *trial = subject;
    if (!trial->descriptor->entity_count) return;
    trial->recording = true;
    cpy_recording_set(trial->descriptor, trial->entities, true);
}

static void record_stop(void *subject, void *object)
{
    (void)object;
    trial_resources *trial = subject;
    if (!trial->recording) return;
    trial->recording = false;
    cpy_recording_set(trial->descriptor, trial->entities, false);
}

static void stop_processes(void *subject, void *object)
{
    (void)object;
    trial_resources *trial = subject;
    cpy_models_stop(&trial->models);
}

static void run_window(trial_resources *trial)
{
    const cpy_trial_header *header = trial->header;
    /* A scheduled event at time zero would run after process starts and
     * clear their first samples. Open an immediate window synchronously. */
    if (!isfinite(header->duration) || header->warmup == 0.0)
        record_start(trial, NULL);
    else
        cmb_event_schedule(record_start, trial, NULL, header->warmup, 0);
    if (isfinite(header->duration)) {
        double end = header->warmup + header->duration;
        cmb_event_schedule(record_stop, trial, NULL, end, 0);
        cmb_event_schedule(stop_processes, trial, NULL, end + header->cooldown, 0);
    }
    cmb_event_queue_execute();
}

static void run_callbacks(trial_resources *trial)
{
    const cpy_trial_descriptor *descriptor = trial->descriptor;
    if (setjmp(*trial->stop) == 0) {
        for (uint64_t i = 0; i < descriptor->start_count; ++i) {
            const cpy_hook_descriptor *hook = &descriptor->starts[i];
            ((cpy_hook_callback)hook->callback)((char *)trial->header + hook->record_offset);
        }
        cpy_models_start(&trial->models, descriptor);
        run_window(trial);
    }
    record_stop(trial, NULL);
}

void cpy_run_end_hook(cpy_hook_callback hook, void *record)
{
    /* Stopping in one end hook must neither re-enter it nor skip its peers. */
    if (setjmp(*active_trial->stop) == 0) hook(record);
}

static void run_trial(void *block)
{
    cpy_logger_apply_flags();
    cpy_trial_header *header = block;
    const cpy_trial_descriptor *descriptor = header->descriptor;
    worker_context *worker = cimba_thread_context();
    if (worker == NULL || !worker_prepare(worker, descriptor)) {
        header->status = CPY_TRIAL_FAILED;
        snprintf(header->failure.error, sizeof(header->failure.error),
                 "cannot allocate worker state");
        cimba_trial_abandon();
    }
    trial_resources *trial = &worker->trial;
    *trial = (trial_resources){
        .header = header, .descriptor = descriptor, .stop = &worker->stop,
        .entities = worker->entities,
        .models = {.header = header, .processes = worker->processes, .signalled_at = -INFINITY},
    };
    active_trial = trial;
    cpy_turns_reset();
    header->status = CPY_TRIAL_RUNNING;
    header->failure.error[0] = '\0';
    cimba_trial_cleanup_set(abandoned_trial, trial);

    cmb_event_queue_initialize(0.0);
    cmb_random_initialize(header->seed);
    trial->random_initialized = true;
    if (descriptor->entity_count != 0)
        cpy_entities_create(trial->entities, descriptor, block);
    if (descriptor->observation_count)
        cpy_observers_subscribe(&trial->observers, descriptor, trial->entities);
    run_callbacks(trial);
    for (uint64_t i = 0; i < descriptor->end_count; ++i) {
        const cpy_hook_descriptor *hook = &descriptor->ends[i];
        cpy_run_end_hook((cpy_hook_callback)hook->callback, (char *)block + hook->record_offset);
    }
    if (trial->models.spawned)
        cpy_models_finish(&trial->models);
    if (descriptor->entity_count)
        cpy_capture_finish(header, descriptor, trial->entities);

    cpy_models_stop(&trial->models);
    clear_trial(trial, CPY_COMPLETED);
    cmb_event_queue_terminate();
    cimba_trial_cleanup_set(NULL, NULL);
    active_trial = NULL;
    header->status = CPY_TRIAL_OK;
}

size_t cpy_trial_header_sizeof(void) { return sizeof(cpy_trial_header); }

uint64_t cpy_run(void *blocks, uint64_t count, size_t block_size, uint32_t workers)
{
    cimba_threads_set(workers);
    return cimba_run(blocks, count, block_size, run_trial);
}
