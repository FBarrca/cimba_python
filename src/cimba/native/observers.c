/* Lifetime of resource-guard subscriptions for observing conditions. */
#include <stdlib.h>

#include "cimba.h"
#include "cmb_priorityqueue.h"
#include "cmb_resourceguard.h"
#include "cmi_hashheap.h"
#include "observers.h"
#include "resource.h"

/*
 * Observing conditions. The engine forwards every signal of a resource guard
 * to the guards registered as its observers (cmb_resourceguard_register), as
 * one cmb_resourceguard_signal each, which looks at the front waiter only. A
 * condition must evaluate every waiter, as cmb_condition_signal does, so each
 * observation registers a relay guard instead: its queue holds one permanent
 * entry whose demand function signals the condition and declines the grant.
 */
typedef struct observer_relay {
    struct cmb_resourceguard guard;
    struct cmb_resourceguard *subjects[2];
    uint64_t subject_count;
} observer_relay;

static bool relay_signal(const struct cmi_resourcebase *rbp,
                         const struct cmb_process *process, const void *context)
{
    (void)process;
    (void)context;
    (void)cmb_condition_signal((struct cmb_condition *)rbp);
    return false;
}

/* The guards whose signals report a change to the entity */
static uint64_t observed_guards(uint32_t kind, void *entity,
                                struct cmb_resourceguard **guards)
{
    if (kind == CPY_ENTITY_RESOURCE) {
        guards[0] = &(((struct cpy_resource *)entity)->guard);
        return 1;
    }
    if (kind == CPY_ENTITY_CONTAINER || kind == CPY_ENTITY_FRACTIONAL) {
        /* A FractionalContainer starts with its cmb_buffer */
        guards[0] = &(((struct cmb_buffer *)entity)->front_guard);
        guards[1] = &(((struct cmb_buffer *)entity)->rear_guard);
        return 2;
    }
    if (kind == CPY_ENTITY_STORE) {
        guards[0] = &(((struct cmb_objectqueue *)entity)->front_guard);
        guards[1] = &(((struct cmb_objectqueue *)entity)->rear_guard);
        return 2;
    }
    if (kind == CPY_ENTITY_PRIORITY_STORE) {
        guards[0] = &(((struct cmb_priorityqueue *)entity)->front_guard);
        guards[1] = &(((struct cmb_priorityqueue *)entity)->rear_guard);
        return 2;
    }
    return 0;
}

/* After every entity exists: one subscribed relay per observation */
void cpy_observers_subscribe(cpy_observers *observers,
                             const cpy_trial_descriptor *descriptor, void **entities)
{
    if (descriptor->observation_count == 0) return;
    observers->relays = calloc(descriptor->observation_count,
                               sizeof(*observers->relays));
    if (observers->relays == NULL) cimba_trial_abandon();
    for (uint64_t i = 0; i < descriptor->observation_count; ++i) {
        const cpy_observation_descriptor *item = &descriptor->observations[i];
        if (item->condition >= descriptor->entity_count ||
            item->subject >= descriptor->entity_count ||
            descriptor->entities[item->condition].kind != CPY_ENTITY_CONDITION)
            cimba_trial_abandon();
        struct cmb_condition *condition = entities[item->condition];
        observer_relay *relay = &observers->relays[i];
        relay->subject_count = observed_guards(
            descriptor->entities[item->subject].kind,
            entities[item->subject], relay->subjects);
        if (relay->subject_count == 0) cimba_trial_abandon();
        cmb_resourceguard_initialize(&(relay->guard), &(condition->base));
        observers->count = i + 1;
        (void)cmi_hashheap_enqueue(&(relay->guard.priority_queue), NULL,
                                   (void *)relay_signal, NULL, NULL, 1u, 0.0, 0);
        for (uint64_t j = 0; j < relay->subject_count; ++j)
            cmb_resourceguard_register(relay->subjects[j], &(relay->guard));
    }
}

/* Before any entity is destroyed, also on abandonment */
void cpy_observers_clear(cpy_observers *observers)
{
    for (uint64_t i = 0; i < observers->count; ++i) {
        observer_relay *relay = &observers->relays[i];
        for (uint64_t j = 0; j < relay->subject_count; ++j)
            (void)cmb_resourceguard_unregister(relay->subjects[j], &(relay->guard));
        cmb_resourceguard_terminate(&(relay->guard));
    }
    free(observers->relays);
    observers->relays = NULL;
    observers->count = 0;
}
