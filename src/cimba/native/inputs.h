#ifndef CIMBA_PY_INPUTS_H
#define CIMBA_PY_INPUTS_H

#include <stdbool.h>
#include "abi.h"

double cpy_sample_distribution(cpy_input_slot *slot);

typedef struct {
    const cpy_feature_type *types;
    cpy_argument *args;
    size_t count;
    uint32_t output_element;
    bool probabilities;
} cpy_features;

/* Treat a scalar as a one-element array of its original type. */
static inline cpy_array_slot cpy_feature_at(const cpy_features *row, size_t i)
{
    cpy_argument *arg = &row->args[i];
    return row->types[i].is_array ? *arg->array : (cpy_array_slot){arg, 1};
}

/* Evaluate one feature row. On success *values is valid until the
 * next evaluation on this worker. A width of -1 denotes predict(). */
const char *cpy_onnx_predict(const cpy_onnx *model, const cpy_features *features,
                             int64_t width, const double **values,
                             char *error, size_t capacity);

static inline cpy_input_slot *cpy_input_at(void *base, const cpy_input_descriptor *item)
{
    return (cpy_input_slot *)((char *)base + item->record_offset + item->field_offset);
}

static inline bool cpy_input_predicted(const cpy_input_slot *slot)
{
    return slot->kind == CPY_INPUT_ONNX || slot->kind == CPY_INPUT_REPLAY;
}

static inline size_t cpy_prediction_count(int64_t width)
{
    return width < 0 ? 1 : (size_t)width;
}

bool cpy_inputs_check(cpy_trial_header *header, void *base,
                      const cpy_input_descriptor *inputs, uint64_t count);
void cpy_inputs_clear(void *base, const cpy_input_descriptor *inputs, uint64_t count);

#endif
