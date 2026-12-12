/* Exercise trial ownership under LeakSanitizer without Python or the JIT. */
#include <assert.h>
#include <math.h>
#include <string.h>

#include "abi.h"
#include "models.h"
#include "nbshim.h"

typedef struct {
    cpy_trial_header header;
    void *buffer;
    void *queue;
    void *condition;
} trial;

typedef struct {
    void *dispatch;
    double *elements;
    int64_t length;
} child;

static void *run(struct cmb_process *process, void *record)
{
    (void)process;
    trial *model = record;
    child *spawned = cpy_model_allocate(sizeof(child), NULL);
    cpy_model_array(spawned, offsetof(child, elements), 128, sizeof(double), NULL, "child");
    cpy_model_start(spawned, NULL, 0, NULL, 0, NULL, 0, NULL, 0);
    cpy_buffer_put(model->buffer, 2);
    cpy_process_hold(1.0);
    if (model->header.trial_index % 2) cpy_reference_fail("child");
    cpy_buffer_get(model->buffer, 1);
    return NULL;
}

int main(void)
{
    const cpy_entity_descriptor entities[] = {
        { .field_offset = offsetof(trial, buffer), .kind = CPY_ENTITY_CONTAINER,
          .reserved = 1, .capacity = 8, .name = "stock" },
        { .field_offset = offsetof(trial, queue), .kind = CPY_ENTITY_STORE,
          .reserved = 1, .capacity = 8, .history_reserve = 4096, .name = "queue" },
        { .field_offset = offsetof(trial, condition), .kind = CPY_ENTITY_CONDITION,
          .name = "ready" },
    };
    const cpy_observation_descriptor observations[] = {{2, 0}, {2, 1}};
    const cpy_process_descriptor process = { .callback = run, .copies = 1, .name = "run" };
    const cpy_trial_descriptor descriptor = {
        .entities = entities, .entity_count = 3,
        .observations = observations, .observation_count = 2,
        .processes = &process, .process_count = 1,
    };
    cpy_logger_flags_off(UINT32_MAX);
    enum { COUNT = 32 };
    for (unsigned workers = 1; workers <= 4; workers *= 4) {
        trial trials[COUNT] = {0};
        for (unsigned i = 0; i < COUNT; ++i) {
            trials[i].header = (cpy_trial_header){
                .trial_index = i, .seed = i + 1, .descriptor = &descriptor, .duration = INFINITY
            };
        }
        uint64_t failures = cpy_run(trials, COUNT, sizeof(trial), workers);
        assert(failures == COUNT / 2);
        for (unsigned i = 0; i < COUNT; ++i) {
            cpy_trial_header *header = &trials[i].header;
            cpy_capture_series *captures = header->capture;
            if (i % 2) {
                assert(header->status == CPY_TRIAL_FAILED && captures == NULL);
                assert(strstr(header->failure.error, "child") != NULL);
            } else {
                assert(header->status == CPY_TRIAL_OK && captures != NULL);
                assert(captures[0].count > 0 && captures[0].time && captures[0].value);
                cpy_capture_release(captures, descriptor.entity_count);
                header->capture = NULL;
            }
        }

        /* Workers must also handle different descriptors in one batch.
         * Alternating with an empty model exercises both resize directions. */
        const cpy_trial_descriptor empty = {0};
        for (unsigned i = 0; i < COUNT; ++i) {
            trials[i] = (trial){.header = {
                .trial_index = i, .seed = i + 1, .duration = INFINITY,
                .descriptor = i % 2 ? &empty : &descriptor,
            }};
        }
        failures = cpy_run(trials, COUNT, sizeof(trial), workers);
        assert(failures == 0);
        for (unsigned i = 0; i < COUNT; ++i) {
            const cpy_trial_header *header = &trials[i].header;
            const cpy_trial_descriptor *layout = header->descriptor;
            assert(header->status == CPY_TRIAL_OK);
            assert((header->capture == NULL) == (i % 2 != 0));
            cpy_capture_release(header->capture, layout->entity_count);
        }
    }
    return 0;
}
