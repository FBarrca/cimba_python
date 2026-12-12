/* Bounds-checked sequential and positional reads, replay and exhaustion. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "cimba.h"
#include "inputs.h"
#include "models.h"

uint32_t cpy_abi_version(void) { return CPY_ABI_VERSION; }
size_t cpy_input_slot_sizeof(void) { return sizeof(cpy_input_slot); }

static double exhausted(cpy_input_slot *slot, uint64_t position)
{
    if (slot->policy == CPY_POLICY_END_TRIAL) {
        cpy_end_trial();
    } else if (slot->policy == CPY_POLICY_EXTEND) {
        slot->required_length = position + 1;
        slot->status = CPY_INPUT_EXHAUSTED;
    } else {
        slot->status = CPY_INPUT_FAILED;
    }
    return NAN;
}

double cpy_input_next(cpy_input_slot *slot)
{
    if (slot->status != CPY_INPUT_OK) return NAN;
    if (slot->kind == CPY_INPUT_DISTRIBUTION) {
        slot->cursor++;
        return cpy_sample_distribution(slot);
    }
    if (slot->kind != CPY_INPUT_ROWS || slot->data == NULL || slot->length == 0) {
        slot->status = CPY_INPUT_FAILED;
        return NAN;
    }
    if (slot->cursor < slot->length)
        return slot->data[slot->cursor++];
    if (slot->policy == CPY_POLICY_WRAP) {
        const double value = slot->data[slot->cursor % slot->length];
        slot->cursor++;
        return value;
    }
    return exhausted(slot, slot->cursor);
}

/* Replay uses the trial sampler and advances exactly the same stream. */
uint32_t cpy_distribution_fill(cpy_input_slot *slot, double *values, uint64_t count)
{
    if (slot == NULL || slot->kind != CPY_INPUT_DISTRIBUTION ||
        (count != 0 && values == NULL))
        return CPY_INPUT_FAILED;
    for (uint64_t i = 0; i < count; ++i) {
        values[i] = cpy_input_next(slot);
        if (slot->status != CPY_INPUT_OK) break;
    }
    return slot->status;
}

/* Indexed fields and time buckets have identical positional semantics.
 * Distribution draws are cached in stream order, even for random access. */
static double positional_read(cpy_input_slot *slot, uint64_t bucket)
{
    if (slot->kind == CPY_INPUT_ROWS) {
        if (slot->data == NULL || slot->length == 0) {
            slot->status = CPY_INPUT_FAILED;
            return NAN;
        }
        if (bucket < slot->length) {
            if (bucket + 1 > slot->cursor) slot->cursor = bucket + 1;
            return slot->data[bucket];
        }
        if (slot->policy == CPY_POLICY_WRAP && slot->length > 0) {
            if (bucket + 1 > slot->cursor) slot->cursor = bucket + 1;
            return slot->data[bucket % slot->length];
        }
        return exhausted(slot, bucket);
    }
    if (slot->kind != CPY_INPUT_DISTRIBUTION || bucket >= SIZE_MAX / sizeof(double)) {
        slot->status = CPY_INPUT_FAILED;
        return NAN;
    }
    while (slot->cursor <= bucket) {
        if (slot->cursor == slot->history_capacity) {
            uint64_t capacity = slot->history_capacity ? slot->history_capacity * 2 : 16;
            if (slot->indexed_size && capacity > slot->indexed_size)
                capacity = slot->indexed_size;
            if (capacity <= slot->history_capacity || capacity > SIZE_MAX / sizeof(double)) {
                slot->status = CPY_INPUT_FAILED;
                return NAN;
            }
            double *expanded = realloc(slot->history, capacity * sizeof(double));
            if (expanded == NULL) {
                slot->status = CPY_INPUT_FAILED;
                return NAN;
            }
            slot->history = expanded;
            slot->history_capacity = capacity;
        }
        const double value = cpy_input_next(slot);
        if (slot->status != CPY_INPUT_OK) return NAN;
        slot->history[slot->cursor - 1] = value;
    }
    return slot->history[bucket];
}

double cpy_series_at(cpy_input_slot *slot, double time)
{
    if (slot->status != CPY_INPUT_OK || !(slot->step > 0) || !isfinite(time)) {
        slot->status = CPY_INPUT_FAILED;
        return NAN;
    }
    const double position = floor((time - slot->origin) / slot->step);
    if (!(position >= 0 && position < 0x1p63)) {
        slot->status = CPY_INPUT_FAILED;
        return NAN;
    }
    return positional_read(slot, (uint64_t)position);
}

double cpy_indexed_get(cpy_input_slot *slot, int64_t index)
{
    if (slot->status != CPY_INPUT_OK) return NAN;
    if (index < 0 || (uint64_t)index >= slot->indexed_size) {
        const cpy_models *models = cpy_current_models();
        if (models != NULL) {
            const cpy_trial_descriptor *descriptor = models->header->descriptor;
            cpy_array_index_fail(descriptor->inputs[slot->binding].name, index,
                                 (int64_t)slot->indexed_size);
        }
        slot->status = CPY_INPUT_FAILED;
        return NAN;
    }
    return positional_read(slot, (uint64_t)index);
}

double cpy_series_now(cpy_input_slot *slot)
{
    return cpy_series_at(slot, cmb_time());
}

void cpy_input_release(cpy_input_slot *slot)
{
    free(slot->history);
    slot->history = NULL;
    slot->history_capacity = 0;
}

static cpy_input_slot *input_at(void *base, const cpy_input_descriptor *item)
{
    return (cpy_input_slot *)((char *)base + item->record_offset + item->field_offset);
}

/* Static and spawned records report exhaustion and unbound inputs identically. */
bool cpy_inputs_check(cpy_trial_header *header, void *base,
                      const cpy_input_descriptor *inputs, uint64_t count)
{
    for (uint64_t i = 0; i < count; ++i) {
        const cpy_input_descriptor *item = &inputs[i];
        const cpy_input_slot *slot = input_at(base, item);
        if (slot->status == CPY_INPUT_OK) continue;
        if (slot->status == CPY_INPUT_EXHAUSTED) {
            header->status = CPY_TRIAL_EXHAUSTED;
            header->failure.retry.binding = slot->binding;
            header->failure.retry.required_length = slot->required_length;
            return true;
        }
        header->status = CPY_TRIAL_FAILED;
        if (slot->kind == CPY_INPUT_EMPTY)
            snprintf(header->failure.error, sizeof(header->failure.error),
                     "%s: optional input is unbound", item->name);
        else
            snprintf(header->failure.error, sizeof(header->failure.error),
                     "%s exhausted after %llu values", item->name,
                     (unsigned long long)slot->cursor);
        return true;
    }
    return false;
}

void cpy_inputs_clear(void *base, const cpy_input_descriptor *inputs, uint64_t count)
{
    for (uint64_t i = 0; i < count; ++i)
        cpy_input_release(input_at(base, &inputs[i]));
}
