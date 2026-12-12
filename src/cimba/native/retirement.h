#ifndef CIMBA_PY_RETIREMENT_H
#define CIMBA_PY_RETIREMENT_H

#include "models.h"

void cpy_retire_process(void *subject, void *object);
bool cpy_exits_without_sweep(const struct cmb_process *process);
void cpy_retired_clear(cpy_models *models, cpy_cleanup how);

#endif
