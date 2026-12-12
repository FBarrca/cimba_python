/* Measurement windows and transfer of completed observations to the host. */
#include <float.h>
#include <stdlib.h>

#include "cimba.h"
#include "cmb_priorityqueue.h"
#include "cmi_dataset.h"
#include "cmi_memutils.h"
#include "capture.h"
#include "resource.h"

/* Start at the capacity the engine would reach by doubling. This is only
 * a hint from a completed run. The ordinary growth path handles longer runs
 * and allocation failure. No buffers survive the capture's lifetime. */
static void reserve_history(struct cmb_timeseries *history, uint64_t samples)
{
    size_t capacity = CMI_DATASET_INIT_SZ;
    if (samples <= capacity || history->ds.cursize != 0) return;
    while (capacity < samples) {
        if (capacity > SIZE_MAX / (2 * sizeof(double))) return;
        capacity *= 2;
    }
    const size_t bytes = capacity * sizeof(double);
    double *values = malloc(bytes);
    double *times = malloc(bytes);
    double *weights = malloc(bytes);
    if (!values || !times || !weights) {
        free(values);
        free(times);
        free(weights);
        return;
    }
    history->ds.xa = values;
    history->ta = times;
    history->wa = weights;
    history->ds.cursize = capacity;
}

void cpy_recording_set(const cpy_trial_descriptor *descriptor, void **entities,
                       bool recording)
{
    for (uint64_t i = 0; i < descriptor->entity_count; ++i) {
        const cpy_entity_descriptor *item = &descriptor->entities[i];
        void *entity = entities[i];
        switch (item->kind) {
        /* Summary methods need the histories even without a capture. */
        case CPY_ENTITY_CONTAINER:
        case CPY_ENTITY_FRACTIONAL:
            if (recording) cmb_buffer_recording_start(entity);
            else cmb_buffer_recording_stop(entity);
            break;
        case CPY_ENTITY_RESOURCE:
            if (recording) cpy_resource_recording_start(entity);
            else cpy_resource_recording_stop(entity);
            break;
        case CPY_ENTITY_DATASET:
            if (recording) cmb_dataset_reset(entity);
            break;
        /* Store.length() reads live state. Only capture uses a history. */
        case CPY_ENTITY_STORE:
            if (!item->reserved) break;
            if (recording) {
                reserve_history(cmb_objectqueue_history(entity), item->history_reserve);
                cmb_objectqueue_recording_start(entity);
            } else cmb_objectqueue_recording_stop(entity);
            break;
        case CPY_ENTITY_PRIORITY_STORE:
            if (!item->reserved) break;
            if (recording) {
                reserve_history(cmb_priorityqueue_history(entity), item->history_reserve);
                cmb_priorityqueue_recording_start(entity);
            } else cmb_priorityqueue_recording_stop(entity);
            break;
        }
    }
}

void cpy_capture_release(cpy_capture_series *capture, uint64_t entity_count)
{
    if (capture == NULL) return;
    for (uint64_t i = 0; i < entity_count; ++i) {
        if (capture[i].time != NULL) cmi_free(capture[i].time);
        if (capture[i].value != NULL) cmi_free(capture[i].value);
    }
    free(capture);
}

/* No user callbacks remain. Move the engine's sample buffers, leaving each
 * registered dataset in its initialized empty state. Engine teardown still
 * owns the dataset itself. The host copies each array once, into NumPy. */
static void take_samples(cpy_capture_series *target, struct cmb_dataset *dataset,
                         struct cmb_timeseries *history)
{
    if (dataset->count == 0) return;
    target->count = dataset->count;
    target->value = dataset->xa;
    dataset->xa = NULL;
    dataset->count = dataset->cursize = 0;
    dataset->min = DBL_MAX;
    dataset->max = -DBL_MAX;
    if (history != NULL) {
        target->time = history->ta;
        history->ta = NULL;
        cmi_free(history->wa);
        history->wa = NULL;
    }
}

void cpy_capture_finish(cpy_trial_header *header, const cpy_trial_descriptor *descriptor,
                        void **entities)
{
    cpy_capture_series *capture = NULL;
    for (uint64_t i = 0; i < descriptor->entity_count; ++i) {
        const cpy_entity_descriptor *item = &descriptor->entities[i];
        if (!item->reserved) continue;
        if (capture == NULL) {
            capture = calloc(descriptor->entity_count, sizeof(*capture));
            if (capture == NULL) cimba_trial_abandon();
            /* Publish before taking ownership so abandonment can release it. */
            header->capture = capture;
        }
        struct cmb_timeseries *history;
        switch (item->kind) {
        case CPY_ENTITY_CONTAINER:
        case CPY_ENTITY_FRACTIONAL:
            history = cmb_buffer_history(entities[i]);
            break;
        case CPY_ENTITY_RESOURCE:
            history = cpy_resource_usage_history(entities[i]);
            break;
        case CPY_ENTITY_STORE:
            history = cmb_objectqueue_history(entities[i]);
            break;
        case CPY_ENTITY_PRIORITY_STORE:
            history = cmb_priorityqueue_history(entities[i]);
            break;
        case CPY_ENTITY_DATASET:
            take_samples(&capture[i], entities[i], NULL);
            continue;
        default:
            continue;
        }
        take_samples(&capture[i], &history->ds, history);
        if (item->kind == CPY_ENTITY_FRACTIONAL)
            for (uint64_t j = 0; j < capture[i].count; ++j)
                capture[i].value[j] /= item->scale;
    }
}
