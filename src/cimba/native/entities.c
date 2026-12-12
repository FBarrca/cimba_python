/* Create static entities and bind their handles. The engine owns abandoned entities. */
#include "cimba.h"
#include "cmb_priorityqueue.h"
#include "entities.h"
#include "fractional.h"
#include "resource.h"

void cpy_entities_create(void **entities, const cpy_trial_descriptor *descriptor,
                         void *block)
{
    for (uint64_t i = 0; i < descriptor->entity_count; ++i) {
        const cpy_entity_descriptor *item = &descriptor->entities[i];
        void *entity = NULL;
        if (item->kind == CPY_ENTITY_CONTAINER) {
            struct cmb_buffer *container = cmb_buffer_create();
            cmb_buffer_initialize(container, item->name, item->capacity);
            if (item->initial) {
                uint64_t amount = item->initial;
                cmb_buffer_put(container, &amount);
            }
            entity = container;
        } else if (item->kind == CPY_ENTITY_FRACTIONAL) {
            struct cpy_fractional *container = cpy_fractional_create();
            cpy_fractional_initialize(container, item->name, item->capacity,
                                      item->scale);
            if (item->initial) {
                uint64_t amount = item->initial;
                cmb_buffer_put(&(container->buffer), &amount);
            }
            entity = container;
        } else if (item->kind == CPY_ENTITY_RESOURCE) {
            struct cpy_resource *resource = cpy_resource_create();
            cpy_resource_initialize(resource, item->name, item->capacity);
            entity = resource;
        } else if (item->kind == CPY_ENTITY_DATASET) {
            struct cmb_dataset *dataset = cmb_dataset_create();
            cmb_dataset_initialize(dataset);
            entity = dataset;
        } else if (item->kind == CPY_ENTITY_STORE) {
            struct cmb_objectqueue *store = cmb_objectqueue_create();
            cmb_objectqueue_initialize(store, item->name, item->capacity);
            entity = store;
        } else if (item->kind == CPY_ENTITY_PRIORITY_STORE) {
            struct cmb_priorityqueue *store = cmb_priorityqueue_create();
            cmb_priorityqueue_initialize(store, item->name, item->capacity);
            entity = store;
        } else if (item->kind == CPY_ENTITY_CONDITION) {
            struct cmb_condition *condition = cmb_condition_create();
            cmb_condition_initialize(condition, item->name);
            entity = condition;
        } else {
            cimba_trial_abandon();
        }
        entities[i] = entity;
        *(void **)((char *)block + item->record_offset + item->field_offset) = entity;
    }
}

void cpy_entities_destroy(void **entities, const cpy_trial_descriptor *descriptor)
{
    for (uint64_t i = 0; i < descriptor->entity_count; ++i) {
        const uint32_t kind = descriptor->entities[i].kind;
        if (kind == CPY_ENTITY_CONTAINER) {
            cmb_buffer_terminate(entities[i]);
            cmb_buffer_destroy(entities[i]);
        } else if (kind == CPY_ENTITY_FRACTIONAL) {
            cpy_fractional_terminate(entities[i]);
            cpy_fractional_destroy(entities[i]);
        } else if (kind == CPY_ENTITY_RESOURCE) {
            cpy_resource_terminate(entities[i]);
            cpy_resource_destroy(entities[i]);
        } else if (kind == CPY_ENTITY_DATASET) {
            cmb_dataset_terminate(entities[i]);
            cmb_dataset_destroy(entities[i]);
        } else if (kind == CPY_ENTITY_STORE) {
            cmb_objectqueue_terminate(entities[i]);
            cmb_objectqueue_destroy(entities[i]);
        } else if (kind == CPY_ENTITY_PRIORITY_STORE) {
            cmb_priorityqueue_terminate(entities[i]);
            cmb_priorityqueue_destroy(entities[i]);
        } else if (kind == CPY_ENTITY_CONDITION) {
            cmb_condition_terminate(entities[i]);
            cmb_condition_destroy(entities[i]);
        }
    }
}
