#ifndef CIMBA_PY_ABI_H
#define CIMBA_PY_ABI_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#define CPY_EXPORT __declspec(dllexport)
#else
#define CPY_EXPORT __attribute__((visibility("default")))
#endif

enum { CPY_ABI_VERSION = 11 };
/* Also the standard-size struct codes used in prediction recordings. */
enum { CPY_ELEMENT_FLOAT = 'd', CPY_ELEMENT_INT = 'q',
       CPY_ELEMENT_UINT = 'Q', CPY_ELEMENT_BOOL = '?' };
/* An ONNX slot evaluates a graph. A replay slot answers from a recording. */
enum { CPY_INPUT_DISTRIBUTION = 1, CPY_INPUT_ROWS = 2, CPY_INPUT_EMPTY = 3,
       CPY_INPUT_ONNX = 4, CPY_INPUT_REPLAY = 5 };
enum { CPY_POLICY_FAIL = 1, CPY_POLICY_WRAP = 2,
       CPY_POLICY_END_TRIAL = 3, CPY_POLICY_EXTEND = 4 };
enum { CPY_INPUT_OK = 0, CPY_INPUT_FAILED = 1, CPY_INPUT_EXHAUSTED = 3 };
enum { CPY_DIST_EXPONENTIAL = 1, CPY_DIST_NORMAL = 2,
       CPY_DIST_GAMMA = 3, CPY_DIST_LOGNORMAL = 4,
       CPY_DIST_WEIBULL = 5, CPY_DIST_POISSON = 6,
       CPY_DIST_TRIANGULAR = 7, CPY_DIST_PERT = 8,
       CPY_DIST_CATEGORICAL = 9, CPY_DIST_UNIFORM = 10,
       CPY_DIST_LOGISTIC = 11, CPY_DIST_CAUCHY = 12,
       CPY_DIST_ERLANG = 13, CPY_DIST_BETA = 14,
       CPY_DIST_PERT_MOD = 15, CPY_DIST_RAYLEIGH = 16,
       CPY_DIST_BERNOULLI = 17, CPY_DIST_GEOMETRIC = 18,
       CPY_DIST_BINOMIAL = 19, CPY_DIST_NEGATIVE_BINOMIAL = 20,
       CPY_DIST_PARETO = 21, CPY_DIST_CHI_SQUARED = 22,
       CPY_DIST_F = 23, CPY_DIST_STUDENT_T = 24,
       CPY_DIST_DICE = 25, CPY_DIST_HYPEREXPONENTIAL = 26,
       CPY_DIST_HYPOEXPONENTIAL = 27 };

enum { CPY_ESTIMATOR_GRAPH = 0, CPY_ESTIMATOR_REGRESSOR = 1, CPY_ESTIMATOR_CLASSIFIER = 2 };

/* The caller pins the serialized graph, feature names and runtime until release. */
typedef struct cpy_onnx cpy_onnx;
CPY_EXPORT cpy_onnx *cpy_onnx_create(const void *api_base, const void *graph,
                                     size_t length, const char *output, uint32_t kind,
                                     const char *const *names, size_t name_count,
                                     uint64_t *features, char *error, size_t capacity);
CPY_EXPORT uint32_t cpy_onnx_prepare(cpy_onnx *model, uint32_t workers, uint32_t limit,
                                     char *error, size_t capacity);
CPY_EXPORT void cpy_onnx_release(cpy_onnx *model);

/* The compiler emits one constant signature per call site. Only the
 * argument words change at run time. A cb.Array lends its field slot
 * (address, length) for the duration of the synchronous call. */
typedef struct cpy_feature_type {
    uint8_t element;             /* CPY_ELEMENT_* */
    uint8_t is_array;
} cpy_feature_type;

typedef struct cpy_array_slot {
    void *data;
    int64_t length;              /* -1 after the owning model was released */
} cpy_array_slot;

typedef union cpy_argument {
    double number;
    int64_t integer;
    uint64_t unsigned_integer;
    uint8_t boolean;
    const cpy_array_slot *array;
} cpy_argument;

/* A recording flattens the arguments. The header is followed by the
 * predicted doubles, one type byte per feature, then the packed feature
 * data. Zero padding aligns the next entry to a double. Keep the header
 * free of padding because strict replay compares it byte for byte. */
typedef struct cpy_prediction {
    double time;
    uint64_t spawn;
    int64_t width;              /* -1 for scalar requests, otherwise the array length */
    uint32_t probabilities;     /* 1 for predict_proba(), 0 for predict() or predict_into() */
    uint32_t output_element;    /* CPY_ELEMENT_* requested by the caller */
    uint64_t features;
    uint64_t bytes;             /* Entire entry, including header and padding */
} cpy_prediction;

/* One trial's requests for one binding, in simulation order. A recording
 * owns data and appends to it. A replay borrows data, with zero capacity,
 * and advances read. In both cases count is the number of requests made. */
typedef struct cpy_prediction_log {
    void *data;
    uint64_t count, bytes, capacity, read;
} cpy_prediction_log;

/* A predicted input never draws from a random stream. Its four words
 * occupy the same storage as a distribution's stream state. */
typedef struct cpy_prediction_state {
    cpy_onnx *model;
    cpy_prediction_log *log;
    uint64_t spawn;
    uint64_t requests;           /* Successful evaluations, including spawned copies */
} cpy_prediction_state;

typedef struct cpy_input_slot {
    uint32_t kind;
    uint32_t policy;
    uint32_t distribution;
    uint32_t status;
    double parameters[4];
    union {
        uint64_t stream_state[4];
        cpy_prediction_state prediction;
    };
    const double *data;
    uint64_t length;
    uint64_t cursor;
    double step;
    double origin;
    double available_after;     /* Negative for unrestricted series */
    uint64_t binding;            /* Original input column, preserved by spawn */
    uint64_t indexed_size;
    double *history;
    union {
        uint64_t history_capacity; /* Distribution history */
        uint64_t required_length;  /* Exhausted finite row */
    };
} cpy_input_slot;

CPY_EXPORT void cpy_prediction_logs_release(cpy_prediction_log *logs, uint64_t count);
CPY_EXPORT double cpy_input_predict(cpy_input_slot *, const cpy_feature_type *, cpy_argument *,
                                    size_t count, uint32_t element);
CPY_EXPORT void cpy_input_fill(cpy_input_slot *, const cpy_array_slot *target,
                               const cpy_feature_type *, cpy_argument *, size_t count,
                               uint32_t element, uint32_t probabilities);

typedef struct cpy_input_retry {
    uint64_t binding;
    uint64_t required_length;
} cpy_input_retry;

typedef union cpy_trial_failure {
    char error[256];                /* CPY_TRIAL_FAILED */
    cpy_input_retry retry;          /* CPY_TRIAL_EXHAUSTED */
} cpy_trial_failure;

typedef struct cpy_trial_header {
    uint64_t seed;
    uint64_t trial_index;
    double warmup;
    double duration;
    double cooldown;
    uint32_t status;
    cpy_trial_failure failure;
    void *capture;
    const struct cpy_trial_descriptor *descriptor;
} cpy_trial_header;

typedef struct cpy_entity_descriptor {
    uint64_t record_offset;
    uint64_t field_offset;
    uint32_t kind;
    uint32_t reserved;         /* Capture requested for this entity */
    uint64_t capacity;
    union {
        uint64_t initial;      /* initial level in whole units or fractional quanta */
        uint64_t history_reserve; /* optional sample count for a captured queue */
    };
    double scale;              /* quanta per unit of a FractionalContainer */
    char name[32];
} cpy_entity_descriptor;

typedef struct cpy_capture_series {
    uint64_t count;
    double *time;
    double *value;
} cpy_capture_series;

typedef struct cpy_process_descriptor {
    uint64_t record_offset;
    void *callback;
    int64_t priority;
    uint64_t copies;
    char name[32];
} cpy_process_descriptor;

typedef struct cpy_hook_descriptor {
    uint64_t record_offset;
    void *callback;
} cpy_hook_descriptor;

typedef struct cpy_input_descriptor {
    uint64_t record_offset;
    uint64_t field_offset;
    char name[96];
} cpy_input_descriptor;

/* A condition observing an entity: indices into the entity table */
typedef struct cpy_observation_descriptor {
    uint64_t condition;
    uint64_t subject;
} cpy_observation_descriptor;

typedef struct cpy_trial_descriptor {
    const cpy_entity_descriptor *entities;
    uint64_t entity_count;
    const cpy_process_descriptor *processes;
    uint64_t process_count;
    const cpy_hook_descriptor *starts;
    uint64_t start_count;
    const cpy_hook_descriptor *ends;
    uint64_t end_count;
    const cpy_input_descriptor *inputs;
    uint64_t input_count;
    const cpy_observation_descriptor *observations;
    uint64_t observation_count;
} cpy_trial_descriptor;

enum { CPY_TRIAL_PENDING = 0, CPY_TRIAL_RUNNING = 1,
       CPY_TRIAL_OK = 2, CPY_TRIAL_FAILED = 3,
       CPY_TRIAL_EXHAUSTED = 4 };
enum { CPY_ENTITY_CONTAINER = 1, CPY_ENTITY_RESOURCE = 2,
       CPY_ENTITY_DATASET = 3, CPY_ENTITY_STORE = 4,
       CPY_ENTITY_PRIORITY_STORE = 5, CPY_ENTITY_CONDITION = 6,
       CPY_ENTITY_FRACTIONAL = 7 };

CPY_EXPORT uint32_t cpy_abi_version(void);
CPY_EXPORT size_t cpy_input_slot_sizeof(void);
CPY_EXPORT size_t cpy_trial_header_sizeof(void);
CPY_EXPORT void cpy_input_seed(cpy_input_slot *slot, uint64_t seed);
CPY_EXPORT void cpy_inputs_seed(void *slots, size_t stride,
                                const uint64_t *seeds, uint64_t count);
CPY_EXPORT double cpy_input_next(cpy_input_slot *slot);
CPY_EXPORT uint32_t cpy_distribution_fill(cpy_input_slot *slot, double *values,
                                           uint64_t count);
CPY_EXPORT double cpy_series_at(cpy_input_slot *slot, double time);
CPY_EXPORT double cpy_series_now(cpy_input_slot *slot);
CPY_EXPORT double cpy_indexed_get(cpy_input_slot *slot, int64_t index);
CPY_EXPORT void cpy_input_release(cpy_input_slot *slot);
CPY_EXPORT void cpy_capture_release(cpy_capture_series *capture,
                                    uint64_t entity_count);
CPY_EXPORT uint64_t cpy_run(void *blocks, uint64_t count,
                             size_t block_size, uint32_t workers);
CPY_EXPORT void *cpy_model_allocate(size_t size, const void *class_descriptor);
CPY_EXPORT void cpy_model_input_bind(cpy_input_slot *slot, const cpy_input_slot *source,
                                     double step, double origin, double available_after,
                                     uint64_t indexed_size);
CPY_EXPORT void cpy_model_start(void *record,
                                const cpy_process_descriptor *processes,
                                uint64_t process_count,
                                const cpy_hook_descriptor *starts,
                                uint64_t start_count,
                                const cpy_hook_descriptor *ends,
                                uint64_t end_count,
                                const cpy_input_descriptor *inputs,
                                uint64_t input_count);
CPY_EXPORT void cpy_model_release(void *record);
CPY_EXPORT void cpy_model_array(void *record, uint64_t offset, int64_t length,
                                uint64_t element_size, const void *initial,
                                const char *label);
CPY_EXPORT void cpy_array_index_fail(const char *label, int64_t index, int64_t length);
CPY_EXPORT void cpy_reference_fail(const char *expected);
CPY_EXPORT int64_t cpy_condition_wait_until(void *condition, void *callback,
                                           void *context, double timeout);
CPY_EXPORT int64_t cpy_model_is_dynamic(void *record);
CPY_EXPORT void cpy_end_trial(void);

#endif
