/* @cb.solvers.highs: solve a linear or mixed-integer problem inside a trial.
 *
 * Each worker owns one HiGHS instance per problem. A trial's first solve
 * passes it the whole problem, which discards everything left by an earlier
 * trial. Later solves send only the numbers that depend on parameters and
 * restart from the previous basis. The result therefore depends on the trial
 * alone and not on which worker runs it. */
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cimba.h"
#include "cmi_coroutine.h"
#include "nbshim.h"
#include "solver.h"

/* Branch and bound needs far more stack than a simulation process has. */
#define SOLVER_STACK_SIZE (8u * 1024u * 1024u)

/* highs_c_api.h */
enum { HIGHS_ERROR = -1, HIGHS_COLUMNWISE = 1, HIGHS_FEASIBLE_POINT = 2 };
enum { MODEL_EMPTY = 6, MODEL_OPTIMAL = 7, MODEL_INFEASIBLE = 8,
       MODEL_UNBOUNDED_OR_INFEASIBLE = 9, MODEL_UNBOUNDED = 10,
       MODEL_ITERATION_LIMIT = 14, MODEL_UNKNOWN = 15, MODEL_SOLUTION_LIMIT = 16 };

typedef struct {
    void *highs;
    double *numbers;             /* the evaluated affine map */
    double *solution;
} worker;

/* Views into worker.numbers */
typedef struct {
    double *cost, *column_lower, *column_upper, *row_lower, *row_upper, *entries, *offset;
} numbers;

struct cpy_solver {
    cpy_highs_api api;
    cpy_solver_program program;
    size_t number_count;
    bool costs_vary, columns_vary, rows_vary, offset_varies;
    bool *used;                  /* parameters that reach the problem */
    worker *workers;
    uint32_t worker_count;
};

static numbers split(const cpy_solver_program *p, double *all)
{
    numbers n;
    n.cost = all;
    n.column_lower = n.cost + p->columns;
    n.column_upper = n.column_lower + p->columns;
    n.row_lower = n.column_upper + p->columns;
    n.row_upper = n.row_lower + p->rows;
    n.entries = n.row_upper + p->rows;
    n.offset = n.entries + p->nonzeros;
    return n;
}

static bool depends(const cpy_solver_program *p, size_t from, size_t count)
{
    for (int64_t k = p->map_start[from]; k < p->map_start[from + count]; ++k)
        if (p->map_index[k] != p->parameters) return true;
    return false;
}

void cpy_solver_release(cpy_solver *solver)
{
    if (!solver) return;
    for (uint32_t i = 0; i < solver->worker_count; ++i) {
        worker *w = &solver->workers[i];
        if (w->highs) solver->api.destroy(w->highs);
        free(w->numbers);
        free(w->solution);
    }
    free(solver->workers);
    free(solver->used);
    free(solver);
}

cpy_solver *cpy_solver_create(const cpy_highs_api *api, const cpy_solver_program *program)
{
    cpy_solver *solver = calloc(1, sizeof(*solver));
    if (!solver) return NULL;
    solver->api = *api;
    solver->program = *program;
    const cpy_solver_program *p = &solver->program;
    const size_t columns = (size_t)p->columns, rows = (size_t)p->rows;
    const size_t entries = (size_t)p->nonzeros;
    solver->number_count = 3 * columns + 2 * rows + entries + 1;
    solver->costs_vary = depends(p, 0, columns);
    solver->columns_vary = depends(p, columns, 2 * columns);
    solver->rows_vary = depends(p, 3 * columns, 2 * rows);
    solver->offset_varies = depends(p, solver->number_count - 1, 1);
    solver->used = calloc((size_t)p->parameters + 1, sizeof(*solver->used));
    if (!solver->used) {
        cpy_solver_release(solver);
        return NULL;
    }
    for (int64_t k = 0; k < p->map_start[solver->number_count]; ++k)
        solver->used[p->map_index[k]] = true;
    return solver;
}

/* Called under the experiment execution lock, before entering cimba_run. */
uint32_t cpy_solver_prepare(cpy_solver *solver, uint32_t workers, char *error, size_t capacity)
{
    const cpy_highs_api *api = &solver->api;
    const cpy_solver_program *p = &solver->program;
    if (workers > solver->worker_count) {
        worker *all = realloc(solver->workers, workers * sizeof(*all));
        if (!all) goto memory;
        memset(all + solver->worker_count, 0, (workers - solver->worker_count) * sizeof(*all));
        solver->workers = all;
        solver->worker_count = workers;
    }
    for (uint32_t i = 0; i < workers; ++i) {
        worker *w = &solver->workers[i];
        if (w->highs) continue;
        if (!w->numbers) w->numbers = malloc(solver->number_count * sizeof(double));
        if (!w->solution) w->solution = malloc((size_t)p->columns * sizeof(double));
        void *highs = w->numbers && w->solution ? api->create() : NULL;
        if (!highs) goto memory;
        /* Trials already run in parallel. A time limit would make results
         * depend on the machine, so only deterministic limits are offered. */
        if (api->set_bool(highs, "output_flag", 0) == HIGHS_ERROR ||
            api->set_int(highs, "threads", 1) == HIGHS_ERROR ||
            api->set_string(highs, "parallel", "off") == HIGHS_ERROR ||
            api->set_double(highs, "mip_rel_gap", p->mip_gap) == HIGHS_ERROR ||
            (p->node_limit >= 0 &&
             api->set_int(highs, "mip_max_nodes", p->node_limit) == HIGHS_ERROR)) {
            api->destroy(highs);
            snprintf(error, capacity, "HiGHS rejected the solver options");
            return 0;
        }
        w->highs = highs;
    }
    return 1;
memory:
    snprintf(error, capacity, "cannot allocate a HiGHS solver");
    return 0;
}

/* Write "Plant.plan: need[2, 0]" for a member and its indices. */
static void describe(char *text, size_t capacity, const char *label,
                     const cpy_solver_member *member, const int64_t *indices)
{
    int used = snprintf(text, capacity, "%s: %s", label, member->name);
    for (int64_t d = 0; d < member->dimensions && used >= 0 && (size_t)used < capacity; ++d)
        used += snprintf(text + used, capacity - (size_t)used, "%s%lld%s", d ? ", " : "[",
                         (long long)indices[d], d + 1 == member->dimensions ? "]" : "");
}

void cpy_solver_check(const cpy_solver_state *state, uint64_t serial, const char *label)
{
    if (serial == 0 || serial == state->serial) return;
    char failure[224];
    snprintf(failure, sizeof failure, "%s: this plan was replaced by a later call; "
             "read what you need before calling again", label);
    cpy_trial_fail(failure);
}

/* A nan would drop out of averages over trials and bias them unnoticed. */
static void require_solution(const cpy_solver_state *state, const char *name, const char *label)
{
    const char *reason;
    switch (state->status) {
    case CPY_SOLVE_INFEASIBLE: reason = "the problem is infeasible"; break;
    case CPY_SOLVE_UNBOUNDED: reason = "the problem is unbounded"; break;
    case CPY_SOLVE_NO_SOLUTION: reason = "none found within node_limit"; break;
    default: return;
    }
    char failure[256];
    snprintf(failure, sizeof failure, "%s has no solution (%s): check plan.status before "
             "reading %s", label, reason, name);
    cpy_trial_fail(failure);
}

double cpy_solver_objective(const cpy_solver_state *state, uint64_t serial, const char *label)
{
    cpy_solver_check(state, serial, label);
    require_solution(state, "objective", label);
    return state->objective;
}

double *cpy_solver_at(cpy_solver_state *state, int64_t index, const int64_t *indices,
                      uint64_t serial, const char *label)
{
    cpy_solver_check(state, serial, label);
    const cpy_solver_member *member = &state->solver->program.members[index];
    int64_t position = 0;
    bool inside = true;
    for (int64_t d = 0; d < member->dimensions && inside; ++d) {
        /* Compare before subtracting: the caller's index can be any int64. */
        inside = indices[d] >= member->first[d] &&
                 indices[d] <= member->first[d] + member->extent[d] - 1;
        if (inside) position = position * member->extent[d] + (indices[d] - member->first[d]);
    }
    const int32_t slot = inside ? member->slots[position] : -1;
    if (slot < 0) {
        char name[128], failure[192];
        describe(name, sizeof name, label, member, indices);
        snprintf(failure, sizeof failure, "%s is not in the Pyomo model", name);
        cpy_trial_fail(failure);
    }
    if (slot >= state->solver->program.parameters) require_solution(state, member->name, label);
    return &state->values[slot];
}

/* Name the parameter in this slot. The search only runs on a failure. */
static void fail_parameter(const cpy_solver *solver, int32_t slot, double value, const char *label)
{
    char name[128] = "", failure[224];
    const cpy_solver_program *p = &solver->program;
    for (int64_t m = 0; m < p->member_count && !name[0]; ++m) {
        const cpy_solver_member *member = &p->members[m];
        int64_t size = 1;
        for (int64_t d = 0; d < member->dimensions; ++d) size *= member->extent[d];
        for (int64_t position = 0; position < size; ++position) {
            if (member->slots[position] != slot) continue;
            int64_t indices[CPY_SOLVER_DIMENSIONS], rest = position;
            for (int64_t d = member->dimensions; d-- > 0; rest /= member->extent[d])
                indices[d] = member->first[d] + rest % member->extent[d];
            describe(name, sizeof name, label, member, indices);
            break;
        }
    }
    snprintf(failure, sizeof failure, isnan(value)
             ? "%s has no value: set it in the method" : "%s is infinite", name);
    cpy_trial_fail(failure);
}

typedef struct {
    const cpy_solver *solver;
    worker *w;
    bool whole;                  /* pass the entire problem first */
    int status;                  /* HiGHS model status, or HIGHS_ERROR */
    bool feasible;
} invocation;

static bool send(const cpy_solver *s, worker *w, bool whole)
{
    const cpy_highs_api *api = &s->api;
    const cpy_solver_program *p = &s->program;
    const numbers n = split(p, w->numbers);
    if (whole) {
        const int sense = p->maximize ? -1 : 1;
        return (p->integrality
            ? api->pass_mip(w->highs, p->columns, p->rows, p->nonzeros, HIGHS_COLUMNWISE, sense,
                            *n.offset, n.cost, n.column_lower, n.column_upper, n.row_lower,
                            n.row_upper, p->column_start, p->entry_row, n.entries, p->integrality)
            : api->pass_lp(w->highs, p->columns, p->rows, p->nonzeros, HIGHS_COLUMNWISE, sense,
                           *n.offset, n.cost, n.column_lower, n.column_upper, n.row_lower,
                           n.row_upper, p->column_start, p->entry_row, n.entries)) != HIGHS_ERROR;
    }
    if (s->costs_vary &&
        api->change_costs(w->highs, 0, p->columns - 1, n.cost) == HIGHS_ERROR) return false;
    if (s->columns_vary && api->change_columns(w->highs, 0, p->columns - 1, n.column_lower,
                                               n.column_upper) == HIGHS_ERROR) return false;
    if (s->rows_vary && api->change_rows(w->highs, 0, p->rows - 1, n.row_lower,
                                         n.row_upper) == HIGHS_ERROR) return false;
    for (int32_t i = 0; i < p->varying_count; ++i) {
        const int32_t k = p->varying[i];
        if (api->change_entry(w->highs, p->entry_row[k], p->entry_column[k],
                              n.entries[k]) == HIGHS_ERROR) return false;
    }
    return !s->offset_varies || api->change_offset(w->highs, *n.offset) != HIGHS_ERROR;
}

static int attempt(const cpy_solver *s, worker *w, bool whole)
{
    if (!send(s, w, whole) || s->api.run(w->highs) == HIGHS_ERROR) return HIGHS_ERROR;
    return s->api.model_status(w->highs);
}

static bool conclusive(int status)
{
    return (status >= MODEL_EMPTY && status <= MODEL_UNBOUNDED) ||
           status == MODEL_ITERATION_LIMIT || status == MODEL_SOLUTION_LIMIT;
}

static void *run_highs(struct cmi_coroutine *stack, void *argument)
{
    (void)stack;
    invocation *call = argument;
    const cpy_solver *s = call->solver;
    worker *w = call->w;
    call->status = attempt(s, w, call->whole);
    /* A warm start can leave the simplex method in numerical trouble. */
    if (!conclusive(call->status) && !call->whole) call->status = attempt(s, w, true);
    if (call->status == MODEL_UNBOUNDED_OR_INFEASIBLE) {
        /* Presolve could not tell which. The solver itself can. */
        s->api.set_string(w->highs, "presolve", "off");
        call->status = attempt(s, w, true);
        s->api.set_string(w->highs, "presolve", "choose");
    }
    int primal = 0;
    call->feasible = conclusive(call->status) &&
        s->api.int_info(w->highs, "primal_solution_status", &primal) != HIGHS_ERROR &&
        primal == HIGHS_FEASIBLE_POINT;
    return NULL;
}

static void on_solver_stack(invocation *call)
{
    /* Reuse one guarded stack per worker. The engine's coroutine registry
     * owns it until thread exit, including across trial failures. */
    static _Thread_local struct cmi_coroutine *stack;
    static _Thread_local invocation current;
    if (!stack) {
        stack = cmi_coroutine_create();
        cmi_coroutine_initialize(stack, run_highs, &current, NULL, SOLVER_STACK_SIZE);
    }
    current = *call;
    /* A symmetric transfer replaces the caller on return. A subsequent
     * hold must still yield to the original scheduler. */
    struct cmi_coroutine *process = cmi_coroutine_current();
    struct cmi_coroutine *caller = process->caller;
    cmi_coroutine_start(stack, NULL);
    process->caller = caller;
    *call = current;
}

void cpy_solver_begin(cpy_solver_state *state, const char *label)
{
    if (state->status == CPY_SOLVE_FILLING) {
        char failure[224];
        snprintf(failure, sizeof failure, "%s was called again before an earlier call "
                 "finished; it cannot wait or call itself", label);
        cpy_trial_fail(failure);
    }
    state->status = CPY_SOLVE_FILLING;
    ++state->serial;
    const cpy_solver_program *p = &state->solver->program;
    memcpy(state->values, p->initial, (size_t)p->parameters * sizeof(double));
}

void cpy_solver_solve(cpy_solver_state *state, const char *label)
{
    cpy_solver *s = state->solver;
    const cpy_solver_program *p = &s->program;
    const uint64_t id = cimba_thread_id();
    if (id >= s->worker_count) cpy_trial_fail("the solver was not prepared for this worker");
    worker *w = &s->workers[id];

    for (int32_t i = 0; i < p->parameters; ++i)
        if (s->used[i] && !isfinite(state->values[i]))
            fail_parameter(s, i, state->values[i], label);
    for (size_t i = 0; i < s->number_count; ++i) {
        double sum = 0.0;
        for (int64_t k = p->map_start[i]; k < p->map_start[i + 1]; ++k)
            sum += p->map_index[k] == p->parameters
                ? p->map_value[k] : p->map_value[k] * state->values[p->map_index[k]];
        w->numbers[i] = sum;
    }

    invocation call = {.solver = s, .w = w, .whole = !p->warm_start || state->solves == 0};
    on_solver_stack(&call);
    ++state->solves;

    int64_t result;
    bool usable = false;
    switch (call.status) {
    case MODEL_EMPTY:
    case MODEL_OPTIMAL:
        result = CPY_SOLVE_OPTIMAL;
        usable = true;
        break;
    case MODEL_INFEASIBLE:
        result = CPY_SOLVE_INFEASIBLE;
        break;
    case MODEL_UNBOUNDED:
        result = CPY_SOLVE_UNBOUNDED;
        break;
    case MODEL_ITERATION_LIMIT:
    case MODEL_SOLUTION_LIMIT:
        usable = call.feasible;
        result = usable ? CPY_SOLVE_FEASIBLE : CPY_SOLVE_NO_SOLUTION;
        break;
    default: {
        char failure[192];
        snprintf(failure, sizeof failure, "%s: HiGHS could not solve the problem (status %d)",
                 label, call.status);
        cpy_trial_fail(failure);
    }
    }

    double *columns = state->values + p->parameters;
    if (usable && s->api.solution(w->highs, w->solution, NULL, NULL, NULL) != HIGHS_ERROR) {
        state->objective = s->api.objective(w->highs);
        for (int32_t j = 0; j < p->columns; ++j)
            /* The solver accepts 0.9999999 as an integer. Model code should not. */
            columns[j] = p->integrality && p->integrality[j]
                ? nearbyint(w->solution[j]) : w->solution[j];
    } else {
        /* Never leave the previous plan where it could pass for a new one. */
        state->objective = NAN;
        for (int32_t j = 0; j < p->columns; ++j) columns[j] = NAN;
    }
    state->status = result;
}
