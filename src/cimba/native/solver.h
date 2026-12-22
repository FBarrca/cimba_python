#ifndef CIMBA_PY_SOLVER_H
#define CIMBA_PY_SOLVER_H

#include "abi.h"

/* The HiGHS C API, in the order of cimba.engine.highs.FUNCTIONS. HiGHS is
 * optional: the host supplies the addresses, so nothing links against it.
 * HighsInt is a 32-bit int in the builds we accept. */
typedef struct cpy_highs_api {
    void *(*create)(void);
    void (*destroy)(void *);
    int (*set_bool)(void *, const char *, int);
    int (*set_int)(void *, const char *, int);
    int (*set_double)(void *, const char *, double);
    int (*set_string)(void *, const char *, const char *);
    int (*pass_lp)(void *, int columns, int rows, int nonzeros, int format, int sense,
                   double offset, const double *cost, const double *column_lower,
                   const double *column_upper, const double *row_lower, const double *row_upper,
                   const int *start, const int *index, const double *value);
    int (*pass_mip)(void *, int columns, int rows, int nonzeros, int format, int sense,
                    double offset, const double *cost, const double *column_lower,
                    const double *column_upper, const double *row_lower, const double *row_upper,
                    const int *start, const int *index, const double *value,
                    const int *integrality);
    int (*change_offset)(void *, double);
    int (*change_costs)(void *, int from, int to, const double *);
    int (*change_columns)(void *, int from, int to, const double *lower, const double *upper);
    int (*change_rows)(void *, int from, int to, const double *lower, const double *upper);
    int (*change_entry)(void *, int row, int column, double value);
    int (*run)(void *);
    int (*model_status)(const void *);
    int (*int_info)(const void *, const char *, int *);
    int (*solution)(const void *, double *column, double *, double *, double *);
    double (*objective)(const void *);
} cpy_highs_api;

/* Dimensions of an index that model code can use. */
#define CPY_SOLVER_DIMENSIONS 8

/* A parameter or variable that model code reads by name. Its integer indices
 * address a dense box; slots[] maps a box position to a trial value, or to -1
 * where the original index set has a hole. */
typedef struct cpy_solver_member {
    const char *name;
    int64_t dimensions;
    const int64_t *first;
    const int64_t *extent;
    const int32_t *slots;
} cpy_solver_member;

/* The problem in neutral form: matrices, plus a sparse affine map from the
 * parameters to every number the solver sees. In order, the rows of the map
 * give the costs, column lower and upper bounds, row lower and upper bounds,
 * matrix entries (by column) and the objective offset. An index equal to
 * `parameters` denotes the constant term. All arrays belong to the host. */
typedef struct cpy_solver_program {
    int32_t parameters, columns, rows, nonzeros;
    int32_t maximize, warm_start, node_limit, varying_count;
    double mip_gap;
    const int64_t *map_start;
    const int32_t *map_index;
    const double *map_value;
    const int32_t *column_start;
    const int32_t *entry_row;
    const int32_t *entry_column;
    const int32_t *integrality;       /* NULL for a linear problem */
    const int32_t *varying;           /* matrix entries that depend on a parameter */
    const cpy_solver_member *members;
    int64_t member_count;
    const double *initial;            /* parameter values before each fill */
} cpy_solver_program;

typedef struct cpy_solver cpy_solver;

/* One solver method of one model in one trial, stored in the trial block. The
 * parameters come first in values[], followed by one value per column. */
typedef struct cpy_solver_state {
    cpy_solver *solver;
    uint64_t serial;                  /* number of the latest call, from 1 */
    uint64_t solves;
    int64_t status;                   /* SolveStatus, or CPY_SOLVE_FILLING */
    double objective;
    double values[];
} cpy_solver_state;

/* cimba.modeling.SolveStatus */
enum { CPY_SOLVE_OPTIMAL = 0, CPY_SOLVE_FEASIBLE = 1, CPY_SOLVE_INFEASIBLE = 2,
       CPY_SOLVE_UNBOUNDED = 3, CPY_SOLVE_NO_SOLUTION = 4 };
enum { CPY_SOLVE_FILLING = -1 };

CPY_EXPORT cpy_solver *cpy_solver_create(const cpy_highs_api *api,
                                         const cpy_solver_program *program);
CPY_EXPORT uint32_t cpy_solver_prepare(cpy_solver *solver, uint32_t workers,
                                       char *error, size_t capacity);
CPY_EXPORT void cpy_solver_release(cpy_solver *solver);
/* A call to a solver method: begin, the method's own code, then solve. */
CPY_EXPORT void cpy_solver_begin(cpy_solver_state *state, const char *label);
CPY_EXPORT void cpy_solver_solve(cpy_solver_state *state, const char *label);
/* Fail the trial if a plan was superseded by a later call. Serial 0 is the
 * problem being filled in. */
CPY_EXPORT void cpy_solver_check(const cpy_solver_state *state, uint64_t serial,
                                 const char *label);
/* The objective and variables fail the trial when there is no solution. */
CPY_EXPORT double cpy_solver_objective(const cpy_solver_state *state, uint64_t serial,
                                       const char *label);
CPY_EXPORT double *cpy_solver_at(cpy_solver_state *state, int64_t member,
                                 const int64_t *indices, uint64_t serial,
                                 const char *label);

#endif
