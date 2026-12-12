#ifndef CIMBA_PY_INPUTS_H
#define CIMBA_PY_INPUTS_H

#include <stdbool.h>
#include "abi.h"

double cpy_sample_distribution(cpy_input_slot *slot);
bool cpy_inputs_check(cpy_trial_header *header, void *base,
                      const cpy_input_descriptor *inputs, uint64_t count);
void cpy_inputs_clear(void *base, const cpy_input_descriptor *inputs, uint64_t count);

#endif
