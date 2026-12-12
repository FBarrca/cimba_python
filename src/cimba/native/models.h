#ifndef CIMBA_PY_MODELS_H
#define CIMBA_PY_MODELS_H

#include <stdbool.h>
#include "abi.h"

struct cmb_process;
typedef void *(*cpy_process_callback)(struct cmb_process *, void *);
typedef void (*cpy_hook_callback)(void *);

typedef enum { CPY_COMPLETED, CPY_ABANDONED } cpy_cleanup;

typedef struct cpy_models {
    cpy_trial_header *header;
    struct cmb_process **processes; /* Static process slots borrowed from the worker */
    uint64_t process_count;
    uint64_t next_input_stream;
    struct spawned_model *spawned;
    struct spawned_model **spawned_index;  /* Open addressing by record */
    uint64_t spawned_index_capacity;
    uint64_t spawned_index_count;
    struct released_static_model *released_static;
    struct retired_process *retired;       /* FIFO in retirement order */
    uint64_t retired_head;
    uint64_t retired_count;
    uint64_t retired_capacity;
    double signalled_at;
} cpy_models;

cpy_models *cpy_current_models(void);
void cpy_run_end_hook(cpy_hook_callback hook, void *record);
void cpy_models_start(cpy_models *models, const cpy_trial_descriptor *descriptor);
void cpy_models_stop(cpy_models *models);
void cpy_models_finish(cpy_models *models);
bool cpy_models_check_inputs(const cpy_models *models);
void cpy_models_clear(cpy_models *models, cpy_cleanup how);

#endif
