/* Run one tree of static models and any models created by its callbacks. */
#include <math.h>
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

typedef struct trial_resources {
    cpy_trial_header *header;
    const cpy_trial_descriptor *descriptor;
    void **entities;
    cpy_models models;
    cpy_observers observers;
    bool random_initialized;
    bool recording;
    bool failed;
} trial_resources;

/* A worker can abandon its current coroutine. Everything needed for recovery
 * lives on the heap until the engine invokes the registered cleanup. */
static _Thread_local trial_resources *active_trial;

cpy_models *cpy_current_models(void)
{
    return active_trial == NULL ? NULL : &active_trial->models;
}

void cpy_trial_fail(const char *reason)
{
    if (active_trial != NULL) {
        cpy_trial_header *header = active_trial->header;
        snprintf(header->error, sizeof(header->error), "%s", reason);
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
}

static void clear_trial(trial_resources *trial, cpy_cleanup how)
{
    const cpy_trial_descriptor *descriptor = trial->descriptor;
    cpy_models_clear(&trial->models, how);
    cpy_observers_clear(&trial->observers);
    if (how == CPY_COMPLETED) {
        cpy_entities_destroy(trial->entities, descriptor);
    } else {
        /* The engine registry will tear down all registered entities and the
         * event queue. A partially transferred capture still belongs to us. */
        cpy_capture_release(trial->header->capture, descriptor->entity_count);
        trial->header->capture = NULL;
    }
    free(trial->entities);
    trial->entities = NULL;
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
            snprintf(header->error, sizeof(header->error), "%s", "native trial aborted");
    }
    clear_trial(trial, CPY_ABANDONED);
    free(trial);
}

static void record_start(void *subject, void *object)
{
    (void)object;
    trial_resources *trial = subject;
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
    record_stop(trial, NULL);
}

static void run_hooks(void *block, const cpy_hook_descriptor *hooks, uint64_t count)
{
    for (uint64_t i = 0; i < count; ++i)
        ((cpy_hook_callback)hooks[i].callback)((char *)block + hooks[i].record_offset);
}

static void run_trial(void *block)
{
    cpy_logger_apply_flags();
    cpy_trial_header *header = block;
    const cpy_trial_descriptor *descriptor = header->descriptor;
    trial_resources *trial = calloc(1, sizeof(*trial));
    if (trial == NULL) {
        header->status = CPY_TRIAL_FAILED;
        snprintf(header->error, sizeof(header->error), "%s", "cannot allocate trial state");
        cimba_trial_abandon();
    }
    trial->header = header;
    trial->descriptor = descriptor;
    trial->models.header = header;
    trial->models.signalled_at = -INFINITY;
    active_trial = trial;
    header->status = CPY_TRIAL_RUNNING;
    header->error[0] = '\0';
    cimba_trial_cleanup_set(abandoned_trial, trial);

    cmb_event_queue_initialize(0.0);
    cmb_random_initialize(header->seed);
    trial->random_initialized = true;
    if (descriptor->entity_count != 0) {
        trial->entities = calloc(descriptor->entity_count, sizeof(*trial->entities));
        if (trial->entities == NULL) cimba_trial_abandon();
        cpy_entities_create(trial->entities, descriptor, block);
    }
    cpy_observers_subscribe(&trial->observers, descriptor, trial->entities);
    run_hooks(block, descriptor->starts, descriptor->start_count);
    cpy_models_start(&trial->models, descriptor);
    run_window(trial);
    run_hooks(block, descriptor->ends, descriptor->end_count);
    cpy_models_finish(&trial->models);
    cpy_capture_finish(header, descriptor, trial->entities);

    cpy_models_stop(&trial->models);
    clear_trial(trial, CPY_COMPLETED);
    cmb_event_queue_terminate();
    cimba_trial_cleanup_set(NULL, NULL);
    active_trial = NULL;
    free(trial);
    header->status = CPY_TRIAL_OK;
}

size_t cpy_trial_header_sizeof(void) { return sizeof(cpy_trial_header); }

uint64_t cpy_run(void *blocks, uint64_t count, size_t block_size, uint32_t workers)
{
    /* Zero restores one worker per core after an explicit process-wide limit. */
    cimba_threads_use(workers);
    return cimba_run(blocks, count, block_size, run_trial);
}
