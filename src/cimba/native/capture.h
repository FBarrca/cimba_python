#ifndef CIMBA_PY_CAPTURE_H
#define CIMBA_PY_CAPTURE_H

#include <stdbool.h>
#include "abi.h"

void cpy_recording_set(const cpy_trial_descriptor *descriptor, void **entities,
                       bool recording);
void cpy_capture_finish(cpy_trial_header *header, const cpy_trial_descriptor *descriptor,
                        void **entities);

#endif
