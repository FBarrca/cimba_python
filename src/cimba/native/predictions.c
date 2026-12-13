/* One request from Input.predict, Input.predict_into or Input.predict_proba.
 * The compiler passes one word per argument. Only recording stores a flat
 * feature row, preserving exact integers and booleans for strict replay. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cimba.h"
#include "inputs.h"
#include "models.h"
#include "nbshim.h"

static size_t element_size(uint8_t element)
{
    return element == CPY_ELEMENT_BOOL ? sizeof(uint8_t) : sizeof(uint64_t);
}

/* Derive the entire layout from the live call, never from a borrowed log. */
static bool make_header(cpy_prediction *entry, const cpy_input_slot *slot, int64_t width,
                        const cpy_features *features)
{
    const size_t count = cpy_prediction_count(width);
    const size_t mask = sizeof(double) - 1;
    if (count > (SIZE_MAX - sizeof(*entry) - mask) / sizeof(double)) return false;
    size_t bytes = sizeof(*entry) + count * sizeof(double);
    size_t columns = 0;
    for (size_t i = 0; i < features->count; ++i) {
        const size_t length = (size_t)cpy_feature_at(features, i).length;
        const size_t stride = 1 + element_size(features->types[i].element);
        if (length > (SIZE_MAX - bytes - mask) / stride) return false;
        columns += length;
        bytes += length * stride;
    }
    *entry = (cpy_prediction){
        .time = cmb_time(), .spawn = slot->prediction.spawn, .width = width,
        .probabilities = features->probabilities, .output_element = features->output_element,
        .features = columns, .bytes = (bytes + mask) & ~mask,
    };
    return true;
}

static bool record(cpy_prediction_log *log, const cpy_prediction *entry,
                   const cpy_features *features, const double *values)
{
    if (entry->bytes > SIZE_MAX - log->bytes) return false;
    const size_t bytes = log->bytes + entry->bytes;
    if (bytes > log->capacity) {
        size_t capacity = bytes > SIZE_MAX / 2 ? bytes : 2 * bytes;
        void *data = realloc(log->data, capacity);
        if (!data) return false;
        log->data = data;
        log->capacity = capacity;
    }
    char *start = (char *)log->data + log->bytes;
    const size_t output = cpy_prediction_count(entry->width) * sizeof(double);
    memcpy(start, entry, sizeof(*entry));
    memcpy(start + sizeof(*entry), values, output);
    char *types = start + sizeof(*entry) + output;
    char *data = types + entry->features;
    for (size_t i = 0; i < features->count; ++i) {
        const cpy_array_slot arg = cpy_feature_at(features, i);
        const uint8_t element = features->types[i].element;
        if (!arg.length) continue;
        size_t n = (size_t)arg.length * element_size(element);
        memset(types, (int)element, (size_t)arg.length);
        memcpy(data, arg.data, n);
        types += arg.length;
        data += n;
    }
    memset(data, 0, (size_t)(start + entry->bytes - data));
    log->bytes = bytes;
    ++log->count;
    return true;
}

static const char *replay(const cpy_prediction_log *log, const cpy_prediction *entry,
                          const cpy_features *features,
                          const double **values, char *error, size_t capacity)
{
    if (log->read == log->bytes) {
        snprintf(error, capacity, "replay exhausted after %llu requests",
                 (unsigned long long)log->count);
        return error;
    }
    if (!log->data || log->read > log->bytes || entry->bytes > log->bytes - log->read)
        goto mismatch;
    const char *start = (const char *)log->data + log->read;
    if (memcmp(start, entry, sizeof(*entry))) goto mismatch;
    const size_t output = cpy_prediction_count(entry->width) * sizeof(double);
    const char *types = start + sizeof(*entry) + output;
    const char *data = types + entry->features;
    for (size_t i = 0; i < features->count; ++i) {
        const cpy_array_slot arg = cpy_feature_at(features, i);
        const uint8_t element = features->types[i].element;
        if (!arg.length) continue;
        size_t n = (size_t)arg.length * element_size(element);
        for (int64_t j = 0; j < arg.length; ++j)
            if (*types++ != (char)element) goto mismatch;
        if (memcmp(data, arg.data, n)) goto mismatch;
        data += n;
    }
    *values = (const double *)(start + sizeof(*entry));
    return NULL;

mismatch:
    snprintf(error, capacity, "replay mismatch at request %llu", (unsigned long long)log->count);
    return error;
}

void cpy_prediction_logs_release(cpy_prediction_log *logs, uint64_t count)
{
    for (uint64_t i = 0; i < count; ++i) {
        /* Only recordings own their buffer. A replay borrows immutable bytes. */
        if (logs[i].capacity) free(logs[i].data);
        logs[i] = (cpy_prediction_log){0};
    }
}

static bool fits_integer(double value)
{
    return value >= -0x1p63 && value < 0x1p63;
}

static _Noreturn void fail(const cpy_input_descriptor *field, const char *reason)
{
    char error[256];
    snprintf(error, sizeof(error), "%s: %s", field->name, reason);
    cpy_trial_fail(error);
}

static const double *request(cpy_input_slot *slot, const cpy_features *features, int64_t width)
{
    cpy_models *models = cpy_current_models();
    if (!models || slot->kind == CPY_INPUT_EMPTY) {
        slot->status = CPY_INPUT_FAILED;
        /* An unbound spawned input needs its own descriptor for diagnostics. */
        if (models) cimba_trial_abandon();
        return NULL;
    }
    cpy_trial_header *trial = models->header;
    const cpy_input_descriptor *field = &trial->descriptor->inputs[slot->binding];
    if (!cpy_input_predicted(slot)) {
        if (width < 0)
            fail(field, "features require inputs.sklearn or inputs.onnx. Use next() for this sequence");
        fail(field, "features require inputs.sklearn or inputs.onnx. Use fill(array) for this sequence");
    }
    for (size_t i = 0; i < features->count; ++i)
        if (cpy_feature_at(features, i).length < 0)
            fail(field, "cannot pass an array as features after its model was released");

    cpy_prediction_log *log = slot->prediction.log;
    cpy_prediction entry;
    if (log && !make_header(&entry, slot, width, features))
        fail(field, "prediction log entry too large");

    char error[192];
    const double *values = NULL;
    const char *reason;
    if (slot->kind == CPY_INPUT_ONNX) {
        reason = cpy_onnx_predict(slot->prediction.model, features, width, &values,
                                  error, sizeof(error));
    } else {
        if (!log) fail(field, "missing prediction log");
        reason = replay(log, &entry, features, &values, error, sizeof(error));
    }
    if (reason) fail(field, reason);

    /* Validate before updating either the destination or the recording.
     * The destination array can itself be one of the features. */
    const size_t count = cpy_prediction_count(width);
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(values[i])) fail(field, "non-finite prediction");
        if (features->output_element == CPY_ELEMENT_INT && !fits_integer(values[i]))
            fail(field, "prediction outside integer range");
    }
    if (slot->kind == CPY_INPUT_REPLAY) {
        log->read += entry.bytes;
        ++log->count;
    } else if (log && !record(log, &entry, features, values)) {
        fail(field, "cannot allocate prediction log");
    }

    /* Count on the original slot, including requests by spawned copies. */
    cpy_input_slot *owner = slot->prediction.spawn ? cpy_input_at(trial, field) : slot;
    owner->cursor += count;
    if (slot->kind == CPY_INPUT_ONNX) ++owner->prediction.requests;
    return values;
}

double cpy_input_predict(cpy_input_slot *slot, const cpy_feature_type *types, cpy_argument *args,
                         size_t count, uint32_t element)
{
    const cpy_features features = {types, args, count, element, false};
    const double *values = request(slot, &features, -1);
    return values ? values[0] : NAN;
}

static void store(void *target, uint32_t element, int64_t i, double value)
{
    if (element == CPY_ELEMENT_INT) ((int64_t *)target)[i] = (int64_t)value;
    else if (element == CPY_ELEMENT_BOOL) ((uint8_t *)target)[i] = value != 0;
    else ((double *)target)[i] = value;
}

void cpy_input_fill(cpy_input_slot *slot, const cpy_array_slot *target,
                    const cpy_feature_type *types, cpy_argument *args, size_t count,
                    uint32_t element, uint32_t probabilities)
{
    const int64_t length = target->length;
    if (length < 0)
        cpy_trial_fail("cannot fill an array after its model was released");
    if (cpy_input_predicted(slot) || count) {
        const cpy_features features = {types, args, count, element, probabilities != 0};
        const double *values = request(slot, &features, length);
        if (!values || !length) return;
        if (element == CPY_ELEMENT_FLOAT)
            memcpy(target->data, values, (size_t)length * sizeof(double));
        else
            for (int64_t i = 0; i < length; ++i) store(target->data, element, i, values[i]);
        return;
    }

    /* Plain sequences advance and exhaust exactly as repeated next() calls. */
    for (int64_t i = 0; i < length; ++i) {
        double value = cpy_input_next(slot);
        if (slot->status != CPY_INPUT_OK) return;
        if (element == CPY_ELEMENT_INT && !fits_integer(value))
            cpy_trial_fail("input outside integer range");
        store(target->data, element, i, value);
    }
}
