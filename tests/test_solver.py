"""cb.Solver: Pyomo problems solved natively inside trials."""

import gc
import weakref
from enum import IntEnum
from math import isnan

import numpy as np
import pytest

pyo = pytest.importorskip("pyomo.environ")
pytest.importorskip("highsbox")

import cimba as cb  # noqa: E402
from cimba.schema import ModelDefinitionError  # noqa: E402
from cimba.solvers import SolverError, highs  # noqa: E402
from cimba.compiler import ModelCompileError  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402

OPTIMAL = cb.SolveStatus.OPTIMAL
PRODUCTS, DAYS = 3, 4
MEAN = np.array([10.0, 14.0, 8.0])


def planning(integer=False, order=(0, 1, 2)):
    """Costs, limits, bounds, matrix entries and the offset all use parameters."""
    m = pyo.ConcreteModel("planning")
    m.P = pyo.Set(initialize=order, ordered=True)
    m.T = pyo.RangeSet(0, DAYS - 1)
    m.need = pyo.Param(m.P, m.T, mutable=True)
    m.hours = pyo.Param(m.P, mutable=True, initialize=1.0)
    m.late_cost = pyo.Param(mutable=True, initialize=9.0)
    m.most = pyo.Param(mutable=True, initialize=30.0)
    m.rent = pyo.Param(mutable=True, initialize=0.0)
    m.make = pyo.Var(m.P, m.T, domain=pyo.NonNegativeReals,
                     bounds=lambda m, p, t: (0, m.most))
    m.stock = pyo.Var(m.P, m.T, domain=pyo.NonNegativeReals)
    m.late = pyo.Var(m.P, m.T, domain=pyo.NonNegativeReals)
    m.balance = pyo.Constraint(m.P, m.T, rule=lambda m, p, t: (
        (m.stock[p, t - 1] - m.late[p, t - 1] if t else 0)
        + m.make[p, t] - m.stock[p, t] + m.late[p, t] == m.need[p, t]))
    m.capacity = pyo.Constraint(m.T, rule=lambda m, t: (
        sum(m.hours[p] * m.make[p, t] for p in m.P) <= 36))
    # Distinct costs make the best plan unique.
    cost = sum((1 + 0.1 * p + 0.01 * t) * m.stock[p, t]
               + (m.late_cost + 0.3 * p + 0.05 * t) * m.late[p, t]
               + 0.001 * (p + 1) * m.make[p, t] for p in m.P for t in m.T)
    if integer:
        m.setup = pyo.Var(m.P, m.T, domain=pyo.Binary)
        m.link = pyo.Constraint(m.P, m.T, rule=lambda m, p, t: (
            m.make[p, t] <= 36 * m.setup[p, t]))
        cost += sum((8 + p) * m.setup[p, t] for p in m.P for t in m.T)
    m.cost = pyo.Objective(expr=cost + m.rent)
    return m


def reference(need, hours, late_cost, most, rent, integer=False):
    """The same problem written directly as matrices, solved by SciPy."""
    n = PRODUCTS * DAYS
    at = lambda block, p, t: block * n + p * DAYS + t  # noqa: E731
    columns = (4 if integer else 3) * n
    cost, upper = np.zeros(columns), np.full(columns, np.inf)
    rows, lower, higher = [], [], []
    for p in range(PRODUCTS):
        for t in range(DAYS):
            cost[at(0, p, t)] = 0.001 * (p + 1)
            cost[at(1, p, t)] = 1 + 0.1 * p + 0.01 * t
            cost[at(2, p, t)] = late_cost + 0.3 * p + 0.05 * t
            upper[at(0, p, t)] = most
            row = np.zeros(columns)
            row[[at(0, p, t), at(2, p, t)]], row[at(1, p, t)] = 1, -1
            if t:
                row[at(1, p, t - 1)], row[at(2, p, t - 1)] = 1, -1
            rows.append(row)
            lower.append(need[p, t])
            higher.append(need[p, t])
            if integer:
                cost[at(3, p, t)], upper[at(3, p, t)] = 8 + p, 1
                row = np.zeros(columns)
                row[at(0, p, t)], row[at(3, p, t)] = 1, -36
                rows.append(row)
                lower.append(-np.inf)
                higher.append(0)
    for t in range(DAYS):
        row = np.zeros(columns)
        row[[at(0, p, t) for p in range(PRODUCTS)]] = hours
        rows.append(row)
        lower.append(-np.inf)
        higher.append(36)
    integrality = np.zeros(columns)
    integrality[3 * n:] = 1
    found = milp(cost, constraints=LinearConstraint(np.array(rows), lower, higher),
                 bounds=Bounds(np.zeros(columns), upper), integrality=integrality)
    assert found.success
    return found.fun + rent, found.x[:n].reshape(PRODUCTS, DAYS)


class Planner(cb.Model):
    """Re-plan each day and carry the shortage or surplus forward."""

    plan: cb.Solver = highs(planning())
    demand: cb.Input[float]
    theta: cb.Param[float] = 1.1
    days: cb.Param[int] = 12
    net: cb.Array[float] = cb.Array(PRODUCTS)
    log: cb.Dataset
    total: cb.Output[float]

    @cb.process
    def run(self):
        total = 0.0
        for day in range(self.days):
            for p in range(PRODUCTS):
                self.plan.hours[p] = 1.0 + 0.01 * ((day + p) % 4)
                for t in range(DAYS):
                    self.plan.need[p, t] = self.theta * MEAN[p]
                self.plan.need[p, 0] -= self.net[p]
            self.plan.late_cost = 9.0 + day % 3
            self.plan.most = 30 - day % 5
            self.plan.rent = 2.0 * day
            if self.plan.solve() != OPTIMAL:
                cb.end_trial()
            self.log.record(self.plan.objective)
            total += self.plan.objective
            for p in range(PRODUCTS):
                self.log.record(self.plan.make[p, 0])
                self.net[p] += self.plan.make[p, 0] - MEAN[p] * self.demand.next()
            cb.hold(1.0)
        self.total = total


def planner(integer=False, demand=None, **options):
    model = IntegerPlanner() if integer else Planner()
    model.plan = highs(planning(integer), mip_gap=0.0, **options)
    model.demand = demand or cb.inputs.dist.gamma(shape=4.0, scale=0.25)
    return model


@pytest.mark.parametrize("integer", [False, True])
@pytest.mark.parametrize("warm_start", [True, False])
def test_every_plan_matches_an_independent_simulation(integer, warm_start):
    days = 12
    demand = np.random.default_rng(4).gamma(4.0, 0.25, days * PRODUCTS)
    model = planner(integer, cb.inputs.trace(demand), warm_start=warm_start)
    model.log = cb.Dataset()
    model.log.capture()
    results = cb.Experiment(model).run(on_failure="raise")
    logged = np.asarray(results[model].log.trial(0, 0)[1]).reshape(days, 1 + PRODUCTS)

    net = np.zeros(PRODUCTS)
    for day in range(days):
        need = np.tile(1.1 * MEAN[:, None], (1, DAYS))
        need[:, 0] -= net
        hours = [1.0 + 0.01 * ((day + p) % 4) for p in range(PRODUCTS)]
        objective, make = reference(need, hours, 9.0 + day % 3, 30 - day % 5, 2.0 * day, integer)
        np.testing.assert_allclose(logged[day, 0], objective, rtol=1e-6)
        if not integer:         # The best integer plan can be tied.
            np.testing.assert_allclose(logged[day, 1:], make[:, 0], atol=1e-6)
        net += logged[day, 1:] - MEAN * demand[day * PRODUCTS:(day + 1) * PRODUCTS]


class IntegerPlanner(cb.Model):
    """The same policy. ``setup`` is a new name, so it needs its own class default."""

    plan: cb.Solver = highs(planning(integer=True), mip_gap=0.0)
    demand: cb.Input[float]
    theta: cb.Param[float] = 1.1
    days: cb.Param[int] = 12
    net: cb.Array[float] = cb.Array(PRODUCTS)
    log: cb.Dataset
    total: cb.Output[float]
    run = Planner.run


@pytest.mark.parametrize("integer", [False, True])
def test_results_do_not_depend_on_workers_chunks_or_earlier_runs(integer):
    model = planner(integer)
    model.days = 4 if integer else 12
    model.theta = cb.sweep(1.0, 1.3)
    experiment = cb.Experiment(model, replications=4 if integer else 25, seed=8)
    first = np.asarray(experiment.run(workers=1, on_failure="raise")[model].total)
    assert np.unique(first).size == first.size
    for workers in (2, 4, 1):
        again = experiment.run(workers=workers)[model].total
        np.testing.assert_array_equal(np.asarray(again), first)
    alone = experiment.only(trials=[(1, 2)])[model].total
    assert np.asarray(alone)[0, 0] == first[1, 2]


def test_solver_can_be_tuned_by_optimization():
    model = planner()
    theta = cb.decision(0.8, 1.6)
    model.theta = theta
    study = cb.Optimization(model, minimize=lambda r: abs(r[model].total - 900.0),
                            replications=4, seed=1)
    evaluations = study.evaluate([{theta: 1.0}, {theta: 1.4}])
    assert evaluations[0].estimate.mean != evaluations[1].estimate.mean


def small(**options):
    m = pyo.ConcreteModel("small")
    m.a = pyo.Param(mutable=True, initialize=4.0)
    m.b = pyo.Param(mutable=True, initialize=0.0)
    m.x = pyo.Var(domain=pyo.NonNegativeReals)
    m.y = pyo.Var(domain=pyo.NonNegativeReals)
    m.top = pyo.Constraint(expr=m.x + m.b * m.y <= m.a)
    m.o = pyo.Objective(expr=2 * m.x + m.b * m.y, sense=pyo.maximize)
    return highs(m, **options)


class Small(cb.Model):
    plan: cb.Solver = small()
    a: cb.Param[float] = 4.0
    b: cb.Param[float] = 0.0
    status: cb.Output[int]
    value: cb.Output[float]
    x: cb.Output[float]

    @cb.process
    def run(self):
        self.plan.a = self.a
        self.plan.b = self.b
        self.status = int(self.plan.solve())
        self.value = self.plan.objective
        self.x = self.plan.x


def run(model, **options):
    return cb.Experiment(model, **options).run(on_failure="raise")[model]


def test_maximize_and_statuses():
    model = Small()
    model.a, model.b = cb.sweeps([4.0, -1.0, 4.0], [0.0, 0.0, -1.0])
    result = run(model)
    assert np.asarray(result.status).ravel().tolist() == [
        cb.SolveStatus.OPTIMAL, cb.SolveStatus.INFEASIBLE, cb.SolveStatus.UNBOUNDED]
    np.testing.assert_allclose(np.asarray(result.value).ravel(), [8.0, np.nan, np.nan])
    np.testing.assert_allclose(np.asarray(result.x).ravel(), [4.0, np.nan, np.nan])


def test_recovers_after_an_infeasible_solve_and_clears_old_values():
    class Repeated(cb.Model):
        plan: cb.Solver = small()
        seen: cb.Dataset
        correct: cb.Output[bool]

        @cb.process
        def run(self):
            before = isnan(self.plan.x)
            self.plan.a = 3
            self.plan.solve()
            first = self.plan.x == 3.0
            self.plan.a = -5
            missing = self.plan.solve() == cb.SolveStatus.INFEASIBLE and isnan(self.plan.x)
            self.plan.a = 7
            again = self.plan.solve() == OPTIMAL and self.plan.x == 7.0
            self.correct = before and first and missing and again

    assert np.asarray(run(Repeated()).correct).all()


def knapsack(n=40, **options):
    rng = np.random.default_rng(3)
    m = pyo.ConcreteModel("knapsack")
    m.I = pyo.RangeSet(1, n)
    m.room = pyo.Param(m.I, mutable=True, initialize=0.0)
    m.take = pyo.Var(m.I, domain=pyo.Integers, bounds=(0, 1))
    weights = rng.integers(20, 90, size=(5, n))
    m.fit = pyo.ConstraintList()
    for row in weights:
        m.fit.add(sum(int(w) * m.take[i] for i, w in zip(m.I, row))
                  <= int(row.sum() // 2) + m.room[1])
    values = weights.sum(axis=0) + rng.integers(1, 40, size=n)
    m.o = pyo.Objective(expr=sum(int(v) * m.take[i] for i, v in zip(m.I, values)),
                        sense=pyo.maximize)
    return highs(m, **options)


class Packing(cb.Model):
    plan: cb.Solver = knapsack()
    status: cb.Output[int]
    whole: cb.Output[bool]
    count: cb.Output[float]

    @cb.process
    def run(self):
        self.status = int(self.plan.solve())
        whole, count = True, 0.0
        for i in range(1, 41):
            value = self.plan.take[i]
            whole = whole and value in (0.0, 1.0)
            count += value
        self.whole, self.count = whole, count


def test_node_limit_reports_whether_a_solution_was_found():
    model = Packing()
    model.plan = knapsack(node_limit=0, mip_gap=0.0)
    result = run(model)
    status = int(np.asarray(result.status)[0, 0])
    assert status in (cb.SolveStatus.FEASIBLE, cb.SolveStatus.NO_SOLUTION)
    if status == cb.SolveStatus.FEASIBLE:
        assert np.asarray(result.whole).all()
    else:
        assert np.isnan(np.asarray(result.count)).all()


def test_branch_and_bound_runs_inside_processes_and_hooks_on_many_workers():
    """HiGHS overflows a simulation process's own stack here."""
    class Both(cb.Model):
        plan: cb.Solver = knapsack(25, mip_gap=0.05)
        a: cb.Output[float]
        b: cb.Output[float]

        @cb.process
        def run(self):
            cb.hold(1.0)
            self.plan.solve()
            self.a = self.plan.objective
            cb.hold(1.0)

        @cb.on_end
        def finish(self):
            self.plan.solve()
            self.b = self.plan.objective

    result = run(Both(), replications=6)
    assert np.ptp(np.asarray(result.a)) == 0.0
    assert (np.asarray(result.a) > 0).all() and (np.asarray(result.b) > 0).all()


def test_index_labels_holes_enums_and_fixed_variables():
    class Site(IntEnum):
        NORTH = 5
        SOUTH = 8

    m = pyo.ConcreteModel()
    m.arcs = pyo.Set(initialize=[(5, -1), (8, 3)])
    m.cap = pyo.Param(m.arcs, mutable=True, initialize=1.0)
    m.flow = pyo.Var(m.arcs, domain=pyo.NonNegativeReals)
    m.held = pyo.Var(initialize=2.5)
    m.held.fix()
    m.unused = pyo.Var(bounds=(1, 1))
    m.limit = pyo.Constraint(m.arcs, rule=lambda m, i, j: m.flow[i, j] <= m.cap[i, j] * m.held)
    m.o = pyo.Objective(expr=m.flow[5, -1] + m.flow[8, 3] + m.held, sense=pyo.maximize)

    class Network(cb.Model):
        plan: cb.Solver = highs(m)
        j: cb.Param[int] = -1
        north: cb.Output[float]
        south: cb.Output[float]
        rest: cb.Output[float]

        @cb.process
        def run(self):
            self.plan.cap[Site.SOUTH, 3] = 4
            self.plan.solve()
            self.north = self.plan.flow[5, self.j]
            self.south = self.plan.flow[Site.SOUTH, 3]
            self.rest = self.plan.held + self.plan.unused + self.plan.objective

    result = run(Network())
    values = [float(np.asarray(v)[0, 0]) for v in (result.north, result.south, result.rest)]
    np.testing.assert_allclose(values, [2.5, 10.0, 2.5 + 1.0 + 15.0])

    network = Network()
    network.j = cb.sweep(3, 99, -(1 << 63), (1 << 63) - 1)
    failed = cb.Experiment(network).run()
    assert failed.failed.all()
    assert [f.reason for f in failed.failures()][:2] == [
        "Network.plan.flow[5, 3]: index is not in the Pyomo model",
        "Network.plan.flow[5, 99]: index is not in the Pyomo model"]


def test_compiled_types():
    from numba import types
    from cimba.compiler.numba_compat import cpu_target
    from cimba.compiler.solvers import SolverViewType

    view = SolverViewType("Planner.plan", highs(planning()))
    context = cpu_target.typing_context
    context.refresh()
    solve = context.resolve_getattr(view, "solve")
    status = context.resolve_function_type(solve, (), {}).return_type
    assert isinstance(status, types.IntEnumMember) and status.dtype == types.int64
    for name in ("objective", "late_cost"):
        assert context.resolve_getattr(view, name) == types.float64


def test_trials_and_fields_keep_separate_values():
    shared = small()

    class Child(cb.Model):
        plan: cb.Solver = shared
        a: cb.Param[float]
        x: cb.Output[float]

        @cb.process
        def run(self):
            self.plan.a = self.a
            self.plan.solve()
            cb.hold(1.0)            # the other child solves the same problem
            self.x = self.plan.x

    class Parent(cb.Model):
        children: list[Child]
        seen: cb.Output[float]

        @cb.on_end
        def read(self):
            self.seen = self.children[1].plan.a

    children = [Child(), Child()]
    children[0].a, children[1].a = 2.0, cb.sweep(5.0, 6.0)
    parent = Parent()
    parent.children = children
    results = cb.Experiment(parent, replications=3).run(on_failure="raise")
    assert np.unique(np.asarray(results[children[0]].x)).tolist() == [2.0]
    np.testing.assert_array_equal(np.asarray(results[children[1]].x)[:, 0], [5.0, 6.0])
    np.testing.assert_array_equal(np.asarray(results[parent].seen)[:, 0], [5.0, 6.0])


def test_unset_and_infinite_parameters_fail_the_trial_by_name():
    class Forgetful(cb.Model):
        plan: cb.Solver = highs(planning())
        value: cb.Param[float]

        @cb.process
        def run(self):
            for p in range(PRODUCTS):
                for t in range(DAYS):
                    if (p, t) != (2, 1):
                        self.plan.need[p, t] = 1.0
            if self.value > 0:
                self.plan.need[2, 1] = self.value
            self.plan.solve()

    model = Forgetful()
    model.value = cb.sweep(0.0, float("inf"), 1.0)
    failures = cb.Experiment(model).run().failures()
    assert [f.reason for f in failures] == [
        "Forgetful.plan.need[2, 1] has no value: set it before solve()",
        "Forgetful.plan.need[2, 1] is infinite"]


def body_error(body):
    model = type("Wrong", (cb.Model,), {
        "__module__": __name__, "__annotations__": {"plan": cb.Solver},
        "plan": highs(planning()), "run": cb.process(body)})
    with pytest.raises(ModelCompileError) as caught:
        cb.Experiment(model()).run()
    return str(caught.value)


def test_mistakes_in_model_code_are_compile_errors():
    def misspelled(self):
        self.plan.neeed[0, 0] = 1.0
    assert "no parameter or variable 'neeed'" in body_error(misspelled)

    def writes_variable(self):
        self.plan.make[0, 0] = 1.0
    assert "make is a variable: solve() chooses its value" in body_error(writes_variable)

    def wrong_dimensions(self):
        self.plan.need[0] = 1.0
    assert "takes 2 indices, got 1" in body_error(wrong_dimensions)

    def whole(self):
        self.plan.need = 1.0
    assert "is indexed: assign its elements" in body_error(whole)

    def fractional(self):
        self.plan.need[0.5, 1] = 1.0
    assert "index with integers" in body_error(fractional)

    def reassigned(self):
        self.plan = self.plan
    assert "assign the solver before the experiment" in body_error(reassigned)

    def read_only(self):
        self.plan.objective = 1.0
    assert "objective is read-only" in body_error(read_only)


def test_components_without_integer_names_explain_themselves():
    m = pyo.ConcreteModel()
    m.site = pyo.Param(["north"], mutable=True, initialize=1.0)
    m.fixed = pyo.Param(initialize=1.0)
    m.x = pyo.Var(bounds=(0, 1))
    m.o = pyo.Objective(expr=m.x * m.site["north"])
    solver = highs(m)
    assert [member.name for member in solver.members] == ["x"]
    assert "'north' is not an integer" in solver.unavailable["site"]
    assert "mutable=True" in solver.unavailable["fixed"]


def problem(build):
    m = pyo.ConcreteModel("m")
    m.p = pyo.Param(mutable=True, initialize=2.0)
    m.q = pyo.Param(mutable=True, initialize=2.0)
    m.x = pyo.Var(bounds=(0, 5))
    m.z = pyo.Var(bounds=(0, 5))
    m.o = pyo.Objective(expr=m.x + m.z)
    build(m)
    return m


@pytest.mark.parametrize("build, message", [
    (lambda m: setattr(m, "c", pyo.Constraint(expr=m.x * m.z <= 1)), "not linear in the variables"),
    (lambda m: setattr(m, "c", pyo.Constraint(expr=m.x**2 <= 1)), "not linear in the variables"),
    (lambda m: setattr(m, "c", pyo.Constraint(expr=m.p * m.q * m.x <= 1)),
     r"not linear in the mutable parameters \(p, q\)"),
    (lambda m: setattr(m, "c", pyo.Constraint(expr=m.x <= 1 / m.p)),
     r"not linear in the mutable parameters \(p\)"),
    (lambda m: m.o.deactivate(), "expected one active objective, found 0"),
    (lambda m: setattr(m, "o2", pyo.Objective(expr=m.x)), "found 2"),
    (lambda m: (setattr(m, "v", pyo.Var([1, 2])),
                setattr(m, "s", pyo.SOSConstraint(var=m.v, sos=1))), "SOSConstraint"),
    (lambda m: setattr(m, "solve", pyo.Var()), "belongs to the solver field"),
    (lambda m: setattr(m, "d", pyo.Var(domain=pyo.Set(initialize=[0, 2, 4]))), "domain"),
])
def test_unsupported_problems_are_rejected_at_conversion(build, message):
    with pytest.raises(SolverError, match=message):
        highs(problem(build))


def test_rejects_other_models_and_options():
    abstract = pyo.AbstractModel()
    abstract.x = pyo.Var()
    for model in (abstract, object()):
        with pytest.raises(SolverError, match="ConcreteModel"):
            highs(model)
    m = problem(lambda m: None)
    for options in ({"mip_gap": -1}, {"node_limit": 1.5}, {"warm_start": 1}):
        with pytest.raises(SolverError):
            highs(m, **options)


def test_conversion_is_a_snapshot_and_leaves_the_model_alone():
    m = pyo.ConcreteModel()
    m.a = pyo.Param(mutable=True, initialize=4.0)
    m.b = pyo.Param(mutable=True, initialize=0.0)
    m.x = pyo.Var(domain=pyo.NonNegativeReals)
    m.y = pyo.Var(domain=pyo.NonNegativeReals)
    m.c = pyo.Constraint(expr=m.x <= m.a)
    m.o = pyo.Objective(expr=m.b - m.x)
    solver = highs(m)
    assert m.a.value == 4.0 and m.x.value is None
    m.a = 100.0
    model = Small()
    model.plan = solver
    assert np.asarray(run(model).x)[0, 0] == 4.0


def test_field_declarations():
    with pytest.raises(ModelDefinitionError, match="give the field a class default"):
        class Missing(cb.Model):
            plan: cb.Solver
        cb.Experiment(Missing())

    model = Small()
    with pytest.raises(TypeError, match="expects a solver"):
        model.plan = 3
    with pytest.raises(TypeError, match="sweep the models"):
        model.plan = cb.sweep(small(), small())
    model.plan = highs(planning())
    with pytest.raises(ModelDefinitionError, match="same parameters and variables"):
        cb.Experiment(model)

    class Other(Small):
        plan: cb.Solver = highs(planning())
    with pytest.raises(ModelDefinitionError, match="same parameters and variables"):
        cb.Experiment(Other())


def test_spawned_models_cannot_hold_a_solver_but_can_use_one():
    class Holder(cb.Model):
        plan: cb.Solver = small()

    class Parent(cb.Model):
        @cb.process
        def run(self):
            cb.spawn(Holder)

    with pytest.raises(ModelCompileError, match="such as the model that holds a solver"):
        cb.Experiment(Parent()).run()

    class Job(cb.Model):
        owner: cb.Ref["Owner"]

        @cb.process
        def run(self):
            self.owner.plan.a = 6.0
            self.owner.plan.solve()
            self.owner.x = self.owner.plan.x
            cb.release(self)

    class Owner(cb.Model):
        plan: cb.Solver = small()
        x: cb.Output[float]

        @cb.process
        def run(self):
            cb.spawn(Job, owner=self)

    Job.__annotations__["owner"] = cb.Ref[Owner]
    assert np.asarray(run(Owner()).x)[0, 0] == 6.0


def test_blocks_and_references():
    m = pyo.ConcreteModel()
    m.a = pyo.Param(mutable=True, initialize=3.0)
    m.b = pyo.Param(mutable=True, initialize=0.0)
    m.site = pyo.Block()
    m.site.v = pyo.Var(domain=pyo.NonNegativeReals)
    m.site.c = pyo.Constraint(expr=m.site.v <= m.a)
    m.x = pyo.Reference(m.site.v)
    m.y = pyo.Var(bounds=(0, 1))
    m.o = pyo.Objective(expr=m.site.v, sense=pyo.maximize)
    solver = highs(m)
    assert solver.describe()["variables"] == 2


def test_parameter_bounds_combine_with_the_domain():
    m = pyo.ConcreteModel()
    m.a = pyo.Param(mutable=True, initialize=0.0)       # upper bound
    m.b = pyo.Param(mutable=True, initialize=0.0)       # lower bound
    m.x = pyo.Var(domain=pyo.Binary, bounds=(0, m.a))
    m.y = pyo.Var(domain=pyo.NonNegativeReals, bounds=(m.b, 9))
    m.o = pyo.Objective(expr=5 * m.x - m.y, sense=pyo.maximize)
    model = Small()
    model.plan = highs(m)
    model.a, model.b = cb.sweeps([0.0, 1.0, 7.0, 1.0], [-2.0, -2.0, 3.0, 10.0])
    result = run(model)
    np.testing.assert_allclose(np.asarray(result.x).ravel(), [0, 1, 1, np.nan])
    np.testing.assert_allclose(np.asarray(result.value).ravel(), [0, 5, 2, np.nan])


def test_describe_diagram_and_lifetime():
    model = Small()
    model.plan = small(node_limit=7)
    row = next(r for r in cb.Experiment(model).describe() if r["field"] == "plan")
    assert row["kind"] == "solver" and row["source"]["node_limit"] == 7
    from cimba import diagrams
    assert diagrams.process_graph(model) is not None
    assert diagrams.structure(model) is not None

    released = weakref.ref(model.plan.native)
    run(model)
    del model, row
    gc.collect()
    assert released() is None


def test_host_code_cannot_solve():
    with pytest.raises(RuntimeError, match="compiled model code"):
        small().solve()
