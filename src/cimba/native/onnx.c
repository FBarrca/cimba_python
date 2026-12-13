/* ONNX Runtime is optional. Only use its versioned C API table, supplied
 * by the host. There is no link-time dependency on the runtime. */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cimba.h"
#include "cmi_coroutine.h"
#include "inputs.h"
#include "vendor/onnxruntime/onnxruntime_c_api.h"

typedef struct {
    ONNXTensorElementDataType type;
    size_t rank;
    int64_t dims[2];
} tensor_spec;

/* Sessions can be shared. Mutable tensors always belong to one worker. */
typedef struct {
    OrtSession *session;
    OrtIoBinding *binding;
    OrtRunOptions *run_options;
    OrtValue *input, *output;
    void *input_data, *output_data;
    size_t width;
    double *converted;          /* Only float32 outputs need conversion. */
    size_t converted_capacity;
} worker;

struct cpy_onnx {
    const OrtApi *api;
    OrtEnv *env;
    OrtSessionOptions *options;
    OrtAllocator *allocator;
    const void *graph;
    size_t length;
    char *input_name, *output_name;
    tensor_spec input, output;
    size_t features;
    uint32_t kind;
    const char *const *names;
    OrtSession **sessions;
    worker *workers;
    uint32_t nsessions, nworkers;
};

static bool success(const OrtApi *api, OrtStatus *status, char *error, size_t capacity)
{
    if (!status) return true;
    snprintf(error, capacity, "%s", api->GetErrorMessage(status));
    api->ReleaseStatus(status);
    return false;
}

/* Every status has a single owner. Copy diagnostics before releasing it. */
#define OK(call) success(api, api->call, error, capacity)

static void clear_output(const OrtApi *api, worker *w)
{
    api->ReleaseIoBinding(w->binding);
    w->binding = NULL;
    api->ReleaseValue(w->output);
    w->output = NULL;
    w->output_data = NULL;
}

static void clear_worker(const OrtApi *api, worker *w)
{
    clear_output(api, w);
    api->ReleaseRunOptions(w->run_options);
    api->ReleaseValue(w->input);
    free(w->converted);
    *w = (worker){0};
}

void cpy_onnx_release(cpy_onnx *model)
{
    if (!model) return;
    const OrtApi *api = model->api;
    for (uint32_t i = 0; i < model->nworkers; ++i) clear_worker(api, &model->workers[i]);
    for (uint32_t i = 0; i < model->nsessions; ++i) api->ReleaseSession(model->sessions[i]);
    free(model->workers);
    free(model->sessions);
    if (model->input_name) model->allocator->Free(model->allocator, model->input_name);
    if (model->output_name) model->allocator->Free(model->allocator, model->output_name);
    api->ReleaseSessionOptions(model->options);
    api->ReleaseEnv(model->env);
    free(model);
}

static bool reserve_sessions(cpy_onnx *model, uint32_t count, char *error, size_t capacity)
{
    if (model->nsessions >= count) return true;
    const OrtApi *api = model->api;
    OrtSession **all = realloc(model->sessions, count * sizeof(*all));
    if (!all) {
        snprintf(error, capacity, "cannot allocate ONNX sessions");
        return false;
    }
    model->sessions = all;
    while (model->nsessions < count) {
        if (!OK(CreateSessionFromArray(model->env, model->graph, model->length,
                                      model->options, &all[model->nsessions]))) return false;
        ++model->nsessions;
    }
    return true;
}

/* Apply the same rules to the declared signature and to the actual output
 * of a dynamic graph. Negative dimensions in the signature are unknown. */
static bool read_tensor(const OrtApi *api, const OrtTensorTypeAndShapeInfo *shape,
                        tensor_spec *spec, bool input, char *error, size_t capacity)
{
    const char *role = input ? "feature" : "prediction";
    if (shape && !OK(GetTensorElementType(shape, &spec->type))) return false;
    if (!shape || (spec->type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                   spec->type != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE)) {
        snprintf(error, capacity, "expected a float32 or float64 %s tensor", role);
        return false;
    }
    if (!OK(GetDimensionsCount(shape, &spec->rank))) return false;
    if (spec->rank > 2 || (input && !spec->rank)) {
        snprintf(error, capacity, "expected one %s row", role);
        return false;
    }
    if (spec->rank && !OK(GetDimensions(shape, spec->dims, spec->rank))) return false;
    if (!input) {
        /* Accept scalars, [N], [1, N] and [N, 1], never a matrix. */
        const int64_t rows = spec->rank ? spec->dims[0] : 1;
        const int64_t cols = spec->rank == 2 ? spec->dims[1] : 1;
        if (!rows || !cols || (rows > 1 && cols > 1)) {
            snprintf(error, capacity, "expected a scalar or nonempty ONNX prediction vector");
            return false;
        }
        return true;
    }
    if (spec->rank == 2) {
        if (spec->dims[0] != 1 && spec->dims[0] != -1) {
            snprintf(error, capacity, "the batch dimension must accept one row");
            return false;
        }
        spec->dims[0] = 1;
    }
    int64_t count = spec->dims[spec->rank - 1];
    if (count <= 0 || (uint64_t)count > SIZE_MAX / sizeof(double)) {
        snprintf(error, capacity, "the feature count must be fixed and positive");
        return false;
    }
    return true;
}

/* Inspect a selected graph input or output without a synthetic prediction. */
static bool inspect(cpy_onnx *model, bool input, size_t index, char *error, size_t capacity)
{
    const OrtApi *api = model->api;
    OrtSession *session = model->sessions[0];
    OrtTypeInfo *type = NULL;
    if (input) {
        if (!OK(SessionGetInputTypeInfo(session, index, &type))) return false;
    } else if (!OK(SessionGetOutputTypeInfo(session, index, &type))) return false;
    const OrtTensorTypeAndShapeInfo *shape = NULL;
    tensor_spec *spec = input ? &model->input : &model->output;
    bool valid = OK(CastTypeInfoToTensorInfo(type, &shape)) &&
                 read_tensor(api, shape, spec, input, error, capacity);
    api->ReleaseTypeInfo(type);
    return valid;
}

cpy_onnx *cpy_onnx_create(const void *api_base, const void *graph, size_t length,
                          const char *output, uint32_t kind, const char *const *names,
                          size_t name_count, uint64_t *features, char *error, size_t capacity)
{
    const OrtApiBase *base = api_base;
    const OrtApi *api = base ? base->GetApi(ORT_API_VERSION) : NULL;
    if (!api) {
        snprintf(error, capacity, "ONNX Runtime C API %d is unavailable", ORT_API_VERSION);
        return NULL;
    }
    cpy_onnx *model = calloc(1, sizeof(*model));
    if (!model) {
        snprintf(error, capacity, "cannot allocate ONNX model");
        return NULL;
    }
    model->api = api;
    model->graph = graph;
    model->length = length;
    /* Cimba parallelizes trials. Operators process a single row at a time. */
    if (!OK(CreateEnv(ORT_LOGGING_LEVEL_FATAL, "cimba", &model->env)) ||
        !OK(GetAllocatorWithDefaultOptions(&model->allocator)) ||
        !OK(CreateSessionOptions(&model->options)) ||
        !OK(SetIntraOpNumThreads(model->options, 1)) ||
        !OK(SetInterOpNumThreads(model->options, 1)) ||
        !reserve_sessions(model, 1, error, capacity)) goto fail;

    OrtSession *session = model->sessions[0];
    size_t inputs, outputs;
    if (!OK(SessionGetInputCount(session, &inputs)) ||
        !OK(SessionGetOutputCount(session, &outputs))) goto fail;
    if (inputs != 1) {
        snprintf(error, capacity, "expected one feature tensor, got %zu inputs", inputs);
        goto fail;
    }
    if (outputs != 1 && !output) {
        snprintf(error, capacity, "select one of the %zu model outputs with output=", outputs);
        goto fail;
    }
    if (!OK(SessionGetInputName(session, 0, model->allocator, &model->input_name)) ||
        !inspect(model, true, 0, error, capacity)) goto fail;
    for (size_t i = 0; i < outputs; ++i) {
        if (!OK(SessionGetOutputName(session, i, model->allocator, &model->output_name))) goto fail;
        if (!output || strcmp(model->output_name, output) == 0) {
            if (!inspect(model, false, i, error, capacity)) goto fail;
            model->features = (size_t)model->input.dims[model->input.rank - 1];
            model->kind = kind;
            if (name_count == model->features) model->names = names;
            *features = model->features;
            return model;
        }
        model->allocator->Free(model->allocator, model->output_name);
        model->output_name = NULL;
    }
    snprintf(error, capacity, "unknown model output '%s'", output);
fail:
    cpy_onnx_release(model);
    return NULL;
}

/* Called under the experiment execution lock, before entering cimba_run.
 * Grow the pool only as needed. A single trial only needs one session. */
uint32_t cpy_onnx_prepare(cpy_onnx *model, uint32_t workers, uint32_t limit,
                          char *error, size_t capacity)
{
    const OrtApi *api = model->api;
    uint32_t count = workers < limit ? workers : limit;
    if (!count || !reserve_sessions(model, count, error, capacity)) return 0;
    if (workers > model->nworkers) {
        worker *all = realloc(model->workers, workers * sizeof(*all));
        if (!all) {
            snprintf(error, capacity, "cannot allocate ONNX worker tensors");
            return 0;
        }
        memset(all + model->nworkers, 0, (workers - model->nworkers) * sizeof(*all));
        model->workers = all;
        model->nworkers = workers;
    }
    for (uint32_t i = 0; i < workers; ++i) {
        worker *w = &model->workers[i];
        OrtSession *session = model->sessions[i % model->nsessions];
        if (w->session == session) continue;
        clear_worker(api, w);
        /* A null run options pointer makes the runtime build defaults for every row. */
        if (!OK(CreateRunOptions(&w->run_options)) ||
            !OK(CreateTensorAsOrtValue(model->allocator, model->input.dims, model->input.rank,
                                       model->input.type, &w->input)) ||
            !OK(GetTensorMutableData(w->input, &w->input_data))) return 0;
        w->session = session;
    }
    return 1;
}

/* Only a failed request needs a second pass over the arguments. */
static const char *feature_count_error(const cpy_onnx *model, const cpy_features *features,
                                       int64_t width, char *error, size_t capacity)
{
    size_t received = 0;
    for (size_t i = 0; i < features->count; ++i)
        received += (size_t)cpy_feature_at(features, i).length;
    size_t used = (size_t)snprintf(error, capacity, "expected %zu feature%s, received %zu",
                                   model->features, model->features == 1 ? "" : "s", received);
    /* With no arguments the caller used next() or fill(array) on a predictor. */
    if (!features->count && used < capacity) {
        const char *call = width < 0 ? "predict(*features)" : "predict_into(array, *features)";
        if (model->kind == CPY_ESTIMATOR_CLASSIFIER) call = "predict_proba(array, *features)";
        used += (size_t)snprintf(error + used, capacity - used, ". Use %s", call);
    }
    if (model->names) {
        for (size_t i = 0; i < model->features && used < capacity; ++i)
            used += (size_t)snprintf(error + used, capacity - used, "%s%s",
                                     i ? ", " : ". Training order: ", model->names[i]);
    }
    return error;
}

static const char *feature_value_error(const cpy_onnx *model, size_t column, const char *reason,
                                       char *error, size_t capacity)
{
    if (model->names)
        snprintf(error, capacity, "%s at feature %zu (%s)", reason, column, model->names[column]);
    else
        snprintf(error, capacity, "%s at feature %zu", reason, column);
    return error;
}

/* Write each scalar or array directly into the worker's input tensor. */
static const char *read_features(const cpy_onnx *model, const cpy_features *features,
                                 int64_t width, void *row, char *error, size_t capacity)
{
    const bool float32 = model->input.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    size_t column = 0;
    for (size_t i = 0; i < features->count; ++i) {
        const cpy_array_slot arg = cpy_feature_at(features, i);
        const uint8_t element = features->types[i].element;
        if ((size_t)arg.length > model->features - column)
            return feature_count_error(model, features, width, error, capacity);
        for (int64_t j = 0; j < arg.length; ++j, ++column) {
            double x;
            switch (element) {
            case CPY_ELEMENT_FLOAT: x = ((const double *)arg.data)[j]; break;
            case CPY_ELEMENT_INT:   x = (double)((const int64_t *)arg.data)[j]; break;
            case CPY_ELEMENT_UINT:  x = (double)((const uint64_t *)arg.data)[j]; break;
            case CPY_ELEMENT_BOOL:  x = ((const uint8_t *)arg.data)[j] != 0; break;
            default: return "invalid prediction feature type";
            }
            if (!isfinite(x))
                return feature_value_error(model, column, isnan(x) ? "NaN" : (x < 0 ? "-Inf" : "+Inf"),
                                           error, capacity);
            if (float32) {
                if (fabs(x) > FLT_MAX)
                    return feature_value_error(model, column, "value outside float32 range",
                                               error, capacity);
                ((float *)row)[column] = (float)x;
            } else {
                ((double *)row)[column] = x;
            }
        }
    }
    if (column != model->features)
        return feature_count_error(model, features, width, error, capacity);
    return NULL;
}

/* Reuse a matching shape, allowing a dynamic batch size of one.
 * Some exporters declare [N, 1] for multi-output regressors. Let
 * the runtime allocate those mismatched outputs on every call. */
static bool can_bind(const tensor_spec *declared, const tensor_spec *actual)
{
    if (declared->rank != actual->rank) return false;
    for (size_t i = 0; i < actual->rank; ++i) {
        if (declared->dims[i] == actual->dims[i]) continue;
        if (i || actual->rank != 2 || declared->dims[0] >= 0 || actual->dims[0] != 1)
            return false;
    }
    return true;
}

/* The first real request determines the output width and storage. */
static bool bind_output(const cpy_onnx *model, worker *w, char *error, size_t capacity)
{
    const OrtApi *api = model->api;
    OrtTensorTypeAndShapeInfo *shape = NULL;
    if (!OK(GetTensorTypeAndShape(w->output, &shape))) return false;
    tensor_spec actual;
    bool valid = read_tensor(api, shape, &actual, false, error, capacity) &&
                 OK(GetTensorShapeElementCount(shape, &w->width));
    api->ReleaseTensorTypeAndShapeInfo(shape);
    if (!valid) return false;
    if (actual.type != model->output.type) {
        snprintf(error, capacity, "prediction type differs from the graph signature");
        return false;
    }
    if (!OK(GetTensorMutableData(w->output, &w->output_data))) return false;
    if (!can_bind(&model->output, &actual)) return true;
    return OK(CreateIoBinding(w->session, &w->binding)) &&
           OK(BindInput(w->binding, model->input_name, w->input)) &&
           OK(BindOutput(w->binding, model->output_name, w->output));
}

/* The output tensor stays alive until the next call. Borrow float64
 * outputs directly and reuse a conversion buffer for float32 graphs. */
static const double *output_values(const cpy_onnx *model, worker *w)
{
    if (model->output.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) return w->output_data;
    if (w->width > w->converted_capacity) {
        if (w->width > SIZE_MAX / sizeof(double)) return NULL;
        double *values = realloc(w->converted, w->width * sizeof(*values));
        if (!values) return NULL;
        w->converted = values;
        w->converted_capacity = w->width;
    }
    const float *row = w->output_data;
    for (size_t i = 0; i < w->width; ++i) w->converted[i] = row[i];
    return w->converted;
}

typedef struct {
    const cpy_onnx *model;
    worker *w;
} invocation;

static void *run_graph(struct cmi_coroutine *stack, void *argument)
{
    (void)stack;
    const invocation *call = argument;
    const cpy_onnx *model = call->model;
    worker *w = call->w;
    if (w->binding)
        return model->api->RunWithBinding(w->session, w->run_options, w->binding);
    const OrtValue *input = w->input;
    const char *xname = model->input_name, *yname = model->output_name;
    return model->api->Run(w->session, w->run_options, &xname, &input, 1,
                           &yname, 1, &w->output);
}

static OrtStatus *infer(const cpy_onnx *model, worker *w)
{
    static _Thread_local invocation call;
    call = (invocation){model, w};
    struct cmi_coroutine *process = cmi_coroutine_current();
    if (process == cmi_coroutine_main()) return run_graph(NULL, &call);

    /* Some CPU kernels need more stack than a simulation process has.
     * Reuse one guarded inference stack per worker. The engine's coroutine
     * registry owns it until thread exit, including across trial failures. */
    static _Thread_local struct cmi_coroutine *stack;
    if (!stack) {
        stack = cmi_coroutine_create();
        cmi_coroutine_initialize(stack, run_graph, &call, NULL, 1024 * 1024);
    }
    /* A symmetric transfer replaces the caller on return. A subsequent
     * hold must still yield to the original scheduler. */
    struct cmi_coroutine *caller = process->caller;
    OrtStatus *status = cmi_coroutine_start(stack, NULL);
    process->caller = caller;
    return status;
}

const char *cpy_onnx_predict(const cpy_onnx *model, const cpy_features *features,
                             int64_t width, const double **values, char *error, size_t capacity)
{
    uint64_t id = cimba_thread_id();
    if (id >= model->nworkers) return "ONNX worker was not prepared";
    worker *w = &model->workers[id];
    if (model->kind == CPY_ESTIMATOR_CLASSIFIER && width < 0)
        return "classifier requires predict_proba(array, *features)";
    if (model->kind == CPY_ESTIMATOR_REGRESSOR && features->probabilities)
        return "regressor requires predict(*features) or predict_into(array, *features)";
    /* A vector predictor can bind a classifier after the model was compiled. */
    if ((model->kind == CPY_ESTIMATOR_CLASSIFIER || features->probabilities) &&
        features->output_element != CPY_ELEMENT_FLOAT)
        return "class probabilities require a cb.Input[float] and a cb.Array[float] destination";
    const char *reason = read_features(model, features, width, w->input_data, error, capacity);
    if (reason) return reason;

    const OrtApi *api = model->api;
    const size_t count = cpy_prediction_count(width);
    /* Unbound outputs can change shape. A different destination width also
     * needs a fresh result, even if a previous row could be bound. */
    if (w->output && (!w->binding || w->width != count)) clear_output(api, w);
    if (!success(api, infer(model, w), error, capacity) ||
        (!w->binding && !bind_output(model, w, error, capacity))) {
        clear_output(api, w);
        return error;
    }
    if (w->width != count) {
        if (width < 0)
            snprintf(error, capacity, "predict requires one value, got %zu. Use predict_into(array, *features)",
                     w->width);
        else
            snprintf(error, capacity, "expected array length %zu for %s, received %zu",
                     w->width, model->kind == CPY_ESTIMATOR_CLASSIFIER || features->probabilities
                               ? "class probabilities" : "prediction outputs", count);
        return error;
    }
    *values = output_values(model, w);
    return *values ? NULL : "cannot allocate ONNX prediction";
}
