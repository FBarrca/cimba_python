#ifndef CIMBA_PY_ENTITIES_H
#define CIMBA_PY_ENTITIES_H

#include "abi.h"

void cpy_entities_create(void **entities, const cpy_trial_descriptor *descriptor,
                         void *block);
void cpy_entities_destroy(void **entities, const cpy_trial_descriptor *descriptor);

#endif
