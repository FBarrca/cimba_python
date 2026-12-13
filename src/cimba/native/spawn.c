/* Model records, arrays and start events owned by one active trial. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cimba.h"
#include "cmi_coroutine.h"
#include "inputs.h"
#include "models.h"
#include "nbshim.h"
#include "retirement.h"

typedef struct spawned_process {
    cpy_process_callback callback;
    void *record;
    struct cmb_process **slot;
} spawned_process;

/* The element buffer of one cb.Array field of a spawned model. The record
 * holds its address and length at field_offset; released with the model. */
typedef struct spawned_array {
    struct spawned_array *next;
    uint64_t field_offset;
    void *elements;
} spawned_array;

typedef struct spawned_model {
    struct spawned_model *next;
    void *record;
    spawned_array *arrays;
    struct cmb_process **processes;
    spawned_process *contexts;
    uint64_t *start_events;
    uint64_t process_count;
    const cpy_hook_descriptor *ends;
    uint64_t end_count;
    const cpy_input_descriptor *inputs;
    uint64_t input_count;
    int released;
} spawned_model;

typedef struct released_static_model {
    struct released_static_model *next;
    void *record;
} released_static_model;

static void deferred_process_start(void *subject, void *object)
{
    (void)object;
    cmb_process_start(subject);
}

static void *run_spawned_process(struct cmb_process *process, void *argument)
{
    spawned_process *context = argument;
    void *result = context->callback(process, context->record);
    cmb_event_schedule(cpy_retire_process, process, context->slot,
                       cmb_time(), 0);
    if (cpy_exits_without_sweep(process)) cmi_coroutine_exit(result);
    return result;
}

/* Spawned models are looked up by record on every release, array, start and
 * is_dynamic call. Released nodes stay registered until the trial ends, so a
 * linear walk of `spawned` costs O(models spawned so far) per call; this index
 * makes the lookup O(1). Nodes are only ever added, never removed. */
static uint64_t spawned_index_slot(const void *record, uint64_t capacity)
{
    return (((uint64_t)(uintptr_t)record >> 4) * UINT64_C(0x9e3779b97f4a7c15)) &
        (capacity - 1u);
}

static void spawned_index_insert(cpy_models *models, spawned_model *node)
{
    if ((models->spawned_index_count + 1u) * 2u > models->spawned_index_capacity) {
        const uint64_t old_capacity = models->spawned_index_capacity;
        spawned_model **old_index = models->spawned_index;
        const uint64_t capacity = old_capacity == 0u ? 1024u : old_capacity * 2u;
        spawned_model **index = calloc((size_t)capacity, sizeof(*index));
        if (index == NULL) cimba_trial_abandon();
        for (uint64_t i = 0; i < old_capacity; ++i) {
            spawned_model *moved = old_index[i];
            if (moved == NULL) continue;
            uint64_t slot = spawned_index_slot(moved->record, capacity);
            while (index[slot] != NULL) slot = (slot + 1u) & (capacity - 1u);
            index[slot] = moved;
        }
        free(old_index);
        models->spawned_index = index;
        models->spawned_index_capacity = capacity;
    }
    const uint64_t capacity = models->spawned_index_capacity;
    uint64_t slot = spawned_index_slot(node->record, capacity);
    while (models->spawned_index[slot] != NULL) slot = (slot + 1u) & (capacity - 1u);
    models->spawned_index[slot] = node;
    models->spawned_index_count++;
}

static spawned_model *spawned_index_find(const cpy_models *models, const void *record)
{
    const uint64_t capacity = models->spawned_index_capacity;
    if (capacity == 0u) return NULL;
    uint64_t slot = spawned_index_slot(record, capacity);
    for (spawned_model *node = models->spawned_index[slot]; node != NULL;
         node = models->spawned_index[slot]) {
        if (node->record == record) return node;
        slot = (slot + 1u) & (capacity - 1u);
    }
    return NULL;
}

static void free_spawned_index(cpy_models *models)
{
    free(models->spawned_index);
    models->spawned_index = NULL;
    models->spawned_index_capacity = 0u;
    models->spawned_index_count = 0u;
}

void *cpy_model_allocate(size_t size, const void *class_descriptor)
{
    cpy_models *models = cpy_current_models();
    if (models == NULL || size < sizeof(void *)) cimba_trial_abandon();
    spawned_model *node = calloc(1, sizeof(*node));
    if (node == NULL) cimba_trial_abandon();
    node->record = calloc(1, size);
    if (node->record == NULL) {
        free(node);
        cimba_trial_abandon();
    }
    *(const void **)node->record = class_descriptor;
    node->next = models->spawned;
    models->spawned = node;
    spawned_index_insert(models, node);
    return node->record;
}

/* Writes the array's (elements, length) pair at offset of the record */
static void array_slot_set(void *record, uint64_t offset, void *elements, int64_t length)
{
    cpy_array_slot *slot = (cpy_array_slot *)((char *)record + offset);
    *slot = (cpy_array_slot){elements, length};
}

static void free_spawned_arrays(spawned_model *node, int64_t length)
{
    while (node->arrays != NULL) {
        spawned_array *array = node->arrays;
        node->arrays = array->next;
        array_slot_set(node->record, array->field_offset, NULL, length);
        free(array->elements);
        free(array);
    }
}

void cpy_model_array(void *record, uint64_t offset, int64_t length,
                     uint64_t element_size, const void *initial, const char *label)
{
    cpy_models *models = cpy_current_models();
    if (models == NULL) cimba_trial_abandon();
    spawned_model *node = spawned_index_find(models, record);
    if (node == NULL || element_size == 0u) cimba_trial_abandon();
    char failure[192];
    if (length < 0) {
        snprintf(failure, sizeof failure, "%s: array length %lld is negative",
                 label, (long long)length);
        cpy_trial_fail(failure);
    }
    if (length == 0) {
        array_slot_set(record, offset, NULL, 0);
        return;
    }
    if ((uint64_t)length > SIZE_MAX / element_size) {
        snprintf(failure, sizeof failure, "%s: array length %lld is too large",
                 label, (long long)length);
        cpy_trial_fail(failure);
    }
    spawned_array *array = calloc(1, sizeof(*array));
    if (array == NULL) cimba_trial_abandon();
    array->elements = calloc((size_t)length, element_size);
    if (array->elements == NULL) {
        free(array);
        snprintf(failure, sizeof failure, "%s: cannot allocate %lld elements",
                 label, (long long)length);
        cpy_trial_fail(failure);
    }
    if (initial != NULL)
        memcpy(array->elements, initial, (size_t)length * element_size);
    array->field_offset = offset;
    array->next = node->arrays;
    node->arrays = array;
    array_slot_set(record, offset, array->elements, length);
}

void cpy_model_input_bind(cpy_input_slot *slot, const cpy_input_slot *source,
                          double step, double origin, double available_after,
                          uint64_t indexed_size)
{
    cpy_models *models = cpy_current_models();
    if (models == NULL || slot == NULL || source == NULL) cimba_trial_abandon();
    /* Copy the binding, not the owner's geometry or mutable read history. */
    *slot = *source;
    slot->step = step;
    slot->origin = origin;
    slot->available_after = available_after;
    slot->history = NULL;
    slot->history_capacity = 0;
    const uint64_t stream = ++models->next_input_stream;
    if (cpy_input_predicted(slot)) {
        if (step > 0 || indexed_size) cpy_trial_fail("predicted sources require an Input");
        slot->prediction.spawn = stream;
        slot->prediction.requests = 0;
        slot->cursor = 0;
        return;
    }
    slot->indexed_size = indexed_size;
    const uint64_t seed = models->header->seed ^
        (stream * UINT64_C(0x9e3779b97f4a7c15)) ^
        UINT64_C(0xd1b54a32d192ed03);
    cpy_input_seed(slot, seed);
}

void cpy_model_start(void *record, const cpy_process_descriptor *processes,
                     uint64_t process_count, const cpy_hook_descriptor *starts,
                     uint64_t start_count, const cpy_hook_descriptor *ends,
                     uint64_t end_count, const cpy_input_descriptor *inputs,
                     uint64_t input_count)
{
    cpy_models *models = cpy_current_models();
    if (models == NULL) cimba_trial_abandon();
    spawned_model *node = spawned_index_find(models, record);
    if (node == NULL || node->processes != NULL) cimba_trial_abandon();
    node->ends = ends;
    node->end_count = end_count;
    node->inputs = inputs;
    node->input_count = input_count;
    for (uint64_t i = 0; i < start_count; ++i)
        ((cpy_hook_callback)starts[i].callback)(record);
    if (node->released) return;
    for (uint64_t i = 0; i < process_count; ++i)
        node->process_count += processes[i].copies;
    node->processes = calloc(node->process_count ? node->process_count : 1,
                             sizeof(*node->processes));
    node->start_events = calloc(node->process_count ? node->process_count : 1,
                                sizeof(*node->start_events));
    node->contexts = calloc(node->process_count ? node->process_count : 1,
                            sizeof(*node->contexts));
    if (node->processes == NULL || node->start_events == NULL || node->contexts == NULL)
        cimba_trial_abandon();
    uint64_t index = 0;
    for (uint64_t i = 0; i < process_count; ++i) {
        const cpy_process_descriptor *item = &processes[i];
        for (uint64_t copy = 0; copy < item->copies; ++copy) {
            struct cmb_process *process = cmb_process_create();
            spawned_process *context = &node->contexts[index];
            context->callback = (cpy_process_callback)item->callback;
            context->record = record;
            context->slot = &node->processes[index];
            cmb_process_initialize(process, item->name,
                                   run_spawned_process, context, item->priority);
            node->processes[index] = process;
            node->start_events[index] = cmb_event_schedule(
                deferred_process_start, process, NULL, cmb_time(),
                item->priority);
            index++;
        }
    }
}

int64_t cpy_model_is_dynamic(void *record)
{
    cpy_models *models = cpy_current_models();
    if (models == NULL) cimba_trial_abandon();
    /* Released nodes remain registered until trial cleanup. Creation mode
     * is independent of whether the model's processes are still active. */
    return spawned_index_find(models, record) != NULL;
}

static int static_model_released(const cpy_models *models, const void *record)
{
    for (released_static_model *node = models->released_static; node != NULL;
         node = node->next)
        if (node->record == record) return 1;
    return 0;
}

static void free_released_static_models(cpy_models *models)
{
    while (models->released_static != NULL) {
        released_static_model *node = models->released_static;
        models->released_static = node->next;
        free(node);
    }
}

static void stop_model_process(struct cmb_process *process,
                               const struct cmb_process *current)
{
    if (process == NULL || process == current) return;
    const enum cmb_process_state state = cmb_process_status(process);
    if (state == CMB_PROCESS_INITIALIZED)
        /* Also cancel a start already handed from our deferred event to Cimba. */
        cmb_event_pattern_cancel(CMB_ANY_ACTION, process, CMB_ANY_OBJECT);
    else if (state == CMB_PROCESS_RUNNING)
        cmb_process_stop(process, NULL);
}

void cpy_model_release(void *record)
{
    cpy_models *models = cpy_current_models();
    if (models == NULL) cimba_trial_abandon();
    spawned_model *node = spawned_index_find(models, record);
    struct cmb_process *current = cmb_process_current();
    if (node == NULL) {
        if (static_model_released(models, record)) cimba_trial_abandon();
        released_static_model *released = calloc(1, sizeof(*released));
        if (released == NULL) cimba_trial_abandon();
        released->record = record;
        released->next = models->released_static;
        models->released_static = released;
        /* Hooks can release a model before its processes are even created. */
        for (uint64_t i = 0; i < models->process_count; ++i) {
            struct cmb_process *process = models->processes[i];
            if (cmb_process_context(process) == record)
                stop_model_process(process, current);
        }
        if (current != NULL && cmb_process_context(current) == record)
            cmb_process_exit(NULL);
        return;
    }
    if (node->released) cimba_trial_abandon();
    node->released = 1;
    /* Nothing of a released model runs again, not even its end hooks, so its
     * arrays go now. The record stays until the trial ends, so references
     * remain valid; their arrays read as length -1 and indexing fails. */
    free_spawned_arrays(node, -1);
    for (uint64_t i = 0; i < node->process_count; ++i) {
        struct cmb_process *process = node->processes[i];
        if (process == NULL) continue;
        if (node->start_events[i] &&
            cmb_event_is_scheduled(node->start_events[i]))
            cmb_event_cancel(node->start_events[i]);
        stop_model_process(process, current);
        cmb_event_schedule(cpy_retire_process, process, &node->processes[i],
                           cmb_time(), 0);
    }
    if (current != NULL)
        for (uint64_t i = 0; i < node->process_count; ++i)
            if (node->processes[i] == current) {
                if (cpy_exits_without_sweep(current)) cmi_coroutine_exit(NULL);
                cmb_process_exit(NULL);
            }
}

static void free_spawned_nodes(cpy_models *models, cpy_cleanup how)
{
    while (models->spawned != NULL) {
        spawned_model *node = models->spawned;
        if (how == CPY_COMPLETED) {
            for (uint64_t i = 0; i < node->process_count; ++i) {
                struct cmb_process *process = node->processes[i];
                if (process == NULL) continue;
                if (node->start_events[i] &&
                    cmb_event_is_scheduled(node->start_events[i]))
                    cmb_event_cancel(node->start_events[i]);
                if (cmb_process_status(process) == CMB_PROCESS_RUNNING)
                    cmb_process_stop(process, NULL);
                cmb_process_terminate(process);
                cmb_process_destroy(process);
            }
        }
        /* Process teardown may abandon the trial. Keep the remaining list
         * valid for the recovery callback until all engine calls succeed. */
        models->spawned = node->next;
        free(node->processes);
        free(node->contexts);
        free(node->start_events);
        free_spawned_arrays(node, -1);
        cpy_inputs_clear(node->record, node->inputs, node->input_count);
        free(node->record);
        free(node);
    }
    free_spawned_index(models);
}

void cpy_models_start(cpy_models *models, const cpy_trial_descriptor *descriptor)
{
    void *block = models->header;
    for (uint64_t i = 0; i < descriptor->process_count; ++i) {
        const cpy_process_descriptor *item = &descriptor->processes[i];
        for (uint64_t copy = 0; copy < item->copies; ++copy) {
            struct cmb_process *process = cmb_process_create();
            cmb_process_initialize(process, item->name,
                                   (cpy_process_callback)item->callback,
                                   (char *)block + item->record_offset,
                                   item->priority);
            models->processes[models->process_count++] = process;
            if (!static_model_released(models, (char *)block + item->record_offset))
                cmb_process_start(process);
        }
    }
}

void cpy_models_stop(cpy_models *models)
{
    for (uint64_t i = 0; i < models->process_count; ++i)
        if (cmb_process_status(models->processes[i]) == CMB_PROCESS_RUNNING)
            cmb_process_stop(models->processes[i], NULL);
    /* Spawned models end with the window too: cancel starts that are still
     * pending and stop running processes, so a spawned process that never
     * finishes cannot keep the trial alive. */
    for (spawned_model *node = models->spawned; node != NULL;
         node = node->next) {
        if (node->released) continue;
        for (uint64_t i = 0; i < node->process_count; ++i) {
            if (node->start_events[i] &&
                cmb_event_is_scheduled(node->start_events[i]))
                cmb_event_cancel(node->start_events[i]);
            struct cmb_process *process = node->processes[i];
            if (process != NULL &&
                cmb_process_status(process) == CMB_PROCESS_RUNNING)
                cmb_process_stop(process, NULL);
        }
    }
}

void cpy_models_finish(cpy_models *models)
{
    for (spawned_model *node = models->spawned; node != NULL;
         node = node->next)
        if (!node->released)
            for (uint64_t i = 0; i < node->end_count; ++i)
                cpy_run_end_hook((cpy_hook_callback)node->ends[i].callback, node->record);
}

bool cpy_models_check_inputs(const cpy_models *models)
{
    for (spawned_model *node = models->spawned; node != NULL; node = node->next)
        if (cpy_inputs_check(models->header, node->record, node->inputs, node->input_count))
            return true;
    return false;
}

void cpy_models_clear(cpy_models *models, cpy_cleanup how)
{
    /* During abandonment the engine registry still owns process objects. */
    if (how == CPY_COMPLETED) {
        for (uint64_t i = 0; i < models->process_count; ++i) {
            cmb_process_terminate(models->processes[i]);
            cmb_process_destroy(models->processes[i]);
        }
    }
    if (models->spawned || models->spawned_index)
        free_spawned_nodes(models, how);
    if (models->retired)
        cpy_retired_clear(models, how);
    free_released_static_models(models);
    models->processes = NULL;
    models->process_count = 0;
}
