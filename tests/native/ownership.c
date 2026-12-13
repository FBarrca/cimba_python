/* Exercise trial ownership under LeakSanitizer without Python or the JIT. */
#include <assert.h>
#include <math.h>
#include <string.h>

#include "abi.h"
#include "models.h"
#include "nbshim.h"

typedef struct {
    cpy_trial_header header;
    cpy_input_slot input;
    void *buffer;
    void *queue;
    void *condition;
} trial;

typedef struct {
    void *dispatch;
    double *elements;
    int64_t length;
} child;

/* One recorded request: predict(0) at time zero, answered with 7. */
typedef struct {
    cpy_prediction header;
    double value;
    char format;
    unsigned char feature[8];
    unsigned char padding[7];
} recorded_request;

static void predict(void *record)
{
    trial *model = record;
    const cpy_feature_type type = { .element = CPY_ELEMENT_UINT };
    cpy_argument arg = { .unsigned_integer = model->header.trial_index % 2 };
    assert(cpy_input_predict(&model->input, &type, &arg, 1, CPY_ELEMENT_FLOAT) == 7.0);
}

/* Replay borrows its log. Only matching requests with a complete entry
 * may consume a value. Alternate these with mismatched and truncated logs. */
static void replay(unsigned workers)
{
    const cpy_input_descriptor input = { .field_offset = offsetof(trial, input), .name = "input" };
    const cpy_hook_descriptor start = { .callback = predict };
    const cpy_trial_descriptor descriptor = {
        .inputs = &input, .input_count = 1, .starts = &start, .start_count = 1,
    };
    const recorded_request saved = {
        .header = { .width = -1, .output_element = CPY_ELEMENT_FLOAT,
                    .features = 1, .bytes = sizeof(saved) },
        .value = 7.0, .format = CPY_ELEMENT_UINT,
    };
    /* A separate allocation ends right after the header. ASan will catch
     * a decoder that reads the payload before checking its length. */
    const cpy_prediction truncated = saved.header;
    enum { COUNT = 32 };
    trial trials[COUNT] = {0};
    cpy_prediction_log logs[COUNT];
    for (unsigned i = 0; i < COUNT; ++i) {
        logs[i] = (cpy_prediction_log){ .data = (void *)&saved, .bytes = sizeof(saved) };
        if (i % 4 == 2)
            logs[i] = (cpy_prediction_log){ .data = (void *)&truncated, .bytes = sizeof(truncated) };
        trials[i].header = (cpy_trial_header){
            .trial_index = i, .seed = i + 1, .descriptor = &descriptor, .duration = INFINITY
        };
        trials[i].input.kind = CPY_INPUT_REPLAY;
        trials[i].input.prediction.log = &logs[i];
    }
    assert(cpy_run(trials, COUNT, sizeof(trial), workers) == COUNT * 3 / 4);
    for (unsigned i = 0; i < COUNT; ++i) {
        assert(logs[i].read == (i % 4 ? 0 : sizeof(saved)));
        assert(logs[i].count == (i % 4 == 0));
        assert(trials[i].input.cursor == logs[i].count);
        if (i % 4) assert(strstr(trials[i].header.failure.error, "replay mismatch at request 0"));
    }
    cpy_prediction_logs_release(logs, COUNT);
}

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
        replay(workers);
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
