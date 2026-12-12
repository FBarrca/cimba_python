#ifndef CIMBA_PY_OBSERVERS_H
#define CIMBA_PY_OBSERVERS_H

#include "abi.h"

typedef struct cpy_observers {
    struct observer_relay *relays;
    uint64_t count;
} cpy_observers;

void cpy_observers_subscribe(cpy_observers *observers,
                             const cpy_trial_descriptor *descriptor, void **entities);
void cpy_observers_clear(cpy_observers *observers);

#endif
