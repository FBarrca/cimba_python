"""@cb.solvers.highs: Pyomo problems solved natively inside trials."""

from enum import IntEnum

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


def make_planner(integer=False, **options):
    """Re-plan each day and carry the shortage or surplus forward."""
    class Planner(cb.Model):
        demand: cb.Input[float] = cb.inputs.dist.gamma(shape=4.0, scale=0.25)
        theta: cb.Param[float] = 1.1
        days: cb.Param[int] = 12
        net: cb.Array[float] = cb.Array(PRODUCTS)
        log: cb.Dataset
        total: cb.Output[float]

        @cb.solvers.highs(planning(integer), mip_gap=0.0, **options)
        def plan(self, m, day: int):
            for p in range(PRODUCTS):
                m.hours[p] = 1.0 + 0.01 * ((day + p) % 4)
                for t in range(DAYS):
                    m.need[p, t] = self.theta * MEAN[p]
                m.need[p, 0] -= self.net[p]
            m.late_cost = 9.0 + day % 3
            m.most = 30 - day % 5
            m.rent = 2.0 * day

        @cb.process
        def run(self):
            total = 0.0
            for day in range(self.days):
                plan = self.plan(day)
                if plan.status != OPTIMAL:
                    cb.end_trial()
                self.log.record(plan.objective)
                total += plan.objective
                for p in range(PRODUCTS):
                    self.log.record(plan.make[p, 0])
                    self.net[p] += plan.make[p, 0] - MEAN[p] * self.demand.next()
                cb.hold(1.0)
            self.total = total

    return Planner()


@pytest.mark.parametrize("integer", [False, True])
@pytest.mark.parametrize("warm_start", [True, False])
def test_every_plan_matches_an_independent_simulation(integer, warm_start):
    days = 12
    demand = np.random.default_rng(4).gamma(4.0, 0.25, days * PRODUCTS)
    model = make_planner(integer, warm_start=warm_start)
    model.demand = cb.inputs.trace(demand)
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


@pytest.mark.parametrize("integer", [False, True])
def test_results_do_not_depend_on_workers_chunks_or_earlier_runs(integer):
    model = make_planner(integer)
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
    model = make_planner()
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


def make_small(problem=None):
    """Solve once and copy the plan into outputs."""
    class Small(cb.Model):
        a: cb.Param[float] = 4.0
        b: cb.Param[float] = 0.0
        status: cb.Output[int]
        value: cb.Output[float]
        x: cb.Output[float]

        @(problem or small())
        def plan(self, m):
            m.a = self.a
            m.b = self.b

        @cb.process
        def run(self):
            plan = self.plan()
            self.status = int(plan.status)
            if plan.status == OPTIMAL:
                self.value = plan.objective
                self.x = plan.x

    return Small()


def run(model, **options):
    return cb.Experiment(model, **options).run(on_failure="raise")[model]


def test_maximize_and_statuses():
    model = make_small()
    model.a, model.b = cb.sweeps([4.0, -1.0, 4.0], [0.0, 0.0, -1.0])
    result = run(model)
    assert np.asarray(result.status).ravel().tolist() == [
        cb.SolveStatus.OPTIMAL, cb.SolveStatus.INFEASIBLE, cb.SolveStatus.UNBOUNDED]
    np.testing.assert_allclose(np.asarray(result.value).ravel(), [8.0, np.nan, np.nan])
    np.testing.assert_allclose(np.asarray(result.x).ravel(), [4.0, np.nan, np.nan])


def test_recovers_after_an_infeasible_solve():
    class Repeated(cb.Model):
        correct: cb.Output[bool]

        @small()
        def plan(self, m, a: float):
            m.a = a

        @cb.process
        def run(self):
            first = self.plan(3.0).x == 3.0
            plan = self.plan(-5.0)
            missing = plan.status == cb.SolveStatus.INFEASIBLE and plan.a == -5.0
            again = self.plan(7.0)
            self.correct = first and missing and again.status == OPTIMAL and again.x == 7.0

    assert np.asarray(run(Repeated()).correct).all()


@pytest.mark.parametrize("read", ["x", "objective"])
@pytest.mark.parametrize("a, b, reason", [(-1.0, 0.0, "infeasible"), (4.0, -1.0, "unbounded")])
def test_reading_a_plan_without_a_solution_fails_the_trial(read, a, b, reason):
    """A nan output would be left out of averages without notice."""
    namespace = {}
    exec(f"def run(self):\n    self.plan()\n    self.out = self.plan().{read}\n", namespace)

    def plan(self, m):
        m.a, m.b = self.a, self.b

    model = type("Unchecked", (cb.Model,), {
        "__module__": __name__, "plan": small()(plan), "run": cb.process(namespace["run"]),
        "__annotations__": {"a": cb.Param[float], "b": cb.Param[float],
                            "out": cb.Output[float]}})()
    model.a, model.b = cb.sweeps([4.0, a], [0.0, b])
    results = cb.Experiment(model).run()
    assert results.failed.ravel().tolist() == [False, True]
    assert results.failures()[0].reason == (
        f"Unchecked.plan has no solution (the problem is {reason}): "
        f"check plan.status before reading {read}")


def test_parameters_start_every_call_at_their_pyomo_values():
    class Reset(cb.Model):
        seen: cb.Dataset

        @small()                    # a = 4, b = 0
        def plan(self, m, change: bool = False, amount: int = 2):
            if change:
                m.a += amount
                m.b = 1

        @cb.process
        def run(self):
            for plan_changed in (True, False, True):
                plan = self.plan(plan_changed)
                self.seen.record(plan.x)
                self.seen.record(plan.a)
                self.seen.record(plan.b)
            self.seen.record(self.plan(True, 5).x)

    model = Reset()
    model.seen = cb.Dataset()
    model.seen.capture()
    results = cb.Experiment(model).run(on_failure="raise")
    assert np.asarray(results[model].seen.trial(0, 0)[1]).tolist() == [
        6, 6, 1, 4, 4, 0, 6, 6, 1, 9]


@pytest.mark.parametrize("read", ["x", "a", "objective", "status"])
def test_reading_a_replaced_plan_fails_the_trial(read):
    source = f"def run(self):\n    old = self.plan(1.0)\n    self.plan(2.0)\n    self.out = float(old.{read})\n"
    namespace = {}
    exec(source, namespace)

    def plan(self, m, a: float):
        m.a = a

    model = type("Stale", (cb.Model,), {
        "__module__": __name__, "__annotations__": {"out": cb.Output[float]},
        "plan": small()(plan), "run": cb.process(namespace["run"])})
    failure, = cb.Experiment(model()).run().failures()
    assert failure.reason.startswith("Stale.plan: this plan was replaced by a later call")


def test_overlapping_calls_fail_the_trial():
    class Waiting(cb.Model):
        @small()
        def plan(self, m):
            cb.hold(1.0)
            m.a = 1.0

        @cb.process(copies=2)
        def run(self):
            self.plan()

    failure, = cb.Experiment(Waiting()).run().failures()
    assert "Waiting.plan was called again before an earlier call finished" in failure.reason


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


def test_node_limit_reports_whether_a_solution_was_found():
    class Packing(cb.Model):
        status: cb.Output[int]
        whole: cb.Output[bool]
        count: cb.Output[float]

        @knapsack(node_limit=0, mip_gap=0.0)
        def plan(self, m):
            pass

        @cb.process
        def run(self):
            plan = self.plan()
            self.status = int(plan.status)
            if plan.status == cb.SolveStatus.NO_SOLUTION:
                return
            whole, count = True, 0.0
            for i in range(1, 41):
                whole = whole and plan.take[i] in (0.0, 1.0)
                count += plan.take[i]
            self.whole, self.count = whole, count

    result = run(Packing())
    status = int(np.asarray(result.status)[0, 0])
    assert status in (cb.SolveStatus.FEASIBLE, cb.SolveStatus.NO_SOLUTION)
    if status == cb.SolveStatus.FEASIBLE:
        assert np.asarray(result.whole).all()


def test_branch_and_bound_runs_inside_processes_and_hooks_on_many_workers():
    """HiGHS overflows a simulation process's own stack here."""
    class Both(cb.Model):
        a: cb.Output[float]
        b: cb.Output[float]

        @knapsack(25, mip_gap=0.05)
        def plan(self, m):
            pass

        @cb.process
        def run(self):
            cb.hold(1.0)
            self.a = self.plan().objective
            cb.hold(1.0)

        @cb.on_end
        def finish(self):
            self.b = self.plan().objective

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
        j: cb.Param[int] = -1
        north: cb.Output[float]
        south: cb.Output[float]
        rest: cb.Output[float]

        @highs(m)
        def plan(self, m):
            m.cap[Site.SOUTH, 3] = 4

        @cb.process
        def run(self):
            plan = self.plan()
            self.north = plan.flow[5, self.j]
            self.south = plan.flow[Site.SOUTH, 3]
            self.rest = plan.held + plan.unused + plan.objective

    result = run(Network())
    values = [float(np.asarray(v)[0, 0]) for v in (result.north, result.south, result.rest)]
    np.testing.assert_allclose(values, [2.5, 10.0, 2.5 + 1.0 + 15.0])

    network = Network()
    network.j = cb.sweep(3, 99, -(1 << 63), (1 << 63) - 1)
    failed = cb.Experiment(network).run()
    assert failed.failed.all()
    assert [f.reason for f in failed.failures()][:2] == [
        "Network.plan: flow[5, 3] is not in the Pyomo model",
        "Network.plan: flow[5, 99] is not in the Pyomo model"]


def test_compiled_types():
    from numba import types
    from cimba.compiler.numba_compat import cpu_target
    from cimba.compiler.solvers import PlanType

    plan = PlanType("Planner.plan", highs(planning()))
    context = cpu_target.typing_context
    context.refresh()
    status = context.resolve_getattr(plan, "status")
    assert isinstance(status, types.IntEnumMember) and status.dtype == types.int64
    for name in ("objective", "late_cost"):
        assert context.resolve_getattr(plan, name) == types.float64


def test_trials_and_models_keep_separate_values():
    class Child(cb.Model):
        a: cb.Param[float]
        x: cb.Output[float]

        @small()
        def plan(self, m):
            m.a = self.a

        @cb.process
        def run(self):
            plan = self.plan()
            cb.hold(1.0)            # the other child solves the same problem
            self.x = plan.x

    class Parent(cb.Model):
        children: list[Child]
        seen: cb.Output[float]

        @cb.on_end
        def read(self):
            self.seen = self.children[1].plan().a

    children = [Child(), Child()]
    children[0].a, children[1].a = 2.0, cb.sweep(5.0, 6.0)
    parent = Parent()
    parent.children = children
    results = cb.Experiment(parent, replications=3).run(on_failure="raise")
    assert np.unique(np.asarray(results[children[0]].x)).tolist() == [2.0]
    np.testing.assert_array_equal(np.asarray(results[children[1]].x)[:, 0], [5.0, 6.0])
    np.testing.assert_array_equal(np.asarray(results[parent].seen)[:, 0], [5.0, 6.0])


def test_subclasses_override_the_problem_and_the_method():
    def capped(n):
        """The same names over sets of different sizes."""
        m = pyo.ConcreteModel()
        m.I = pyo.RangeSet(1, n)
        m.cap = pyo.Param(m.I, mutable=True, initialize=1.0)
        m.x = pyo.Var(m.I, domain=pyo.NonNegativeReals)
        m.c = pyo.Constraint(m.I, rule=lambda m, i: m.x[i] <= m.cap[i])
        m.o = pyo.Objective(expr=sum(m.x[i] for i in m.I), sense=pyo.maximize)
        return m

    class Rule(cb.Model):
        base: cb.Param[float] = 1.0

        @highs(capped(2))
        def plan(self, m, cap: float):
            m.cap[1] = cap * self.base

    class Larger(Rule):             # another problem, the same method
        extra: cb.Param[float] = 100.0
        plan = highs(capped(5))(Rule.plan)

    class Changed(Rule):
        extra: cb.Param[float] = 100.0

        @highs(capped(2))
        def plan(self, m, cap: float):
            m.cap[2] = cap * self.extra

    class User(cb.Model):
        rule: Rule
        total: cb.Output[float]
        first: cb.Output[float]

        @cb.process
        def run(self):
            plan = self.rule.plan(3.0)      # typed as Rule
            self.total, self.first = plan.objective, plan.x[1]

    user = User()
    user.rule = cb.sweep(Rule(), Larger(), Changed())
    results = cb.Experiment(user).run(on_failure="raise")[user]
    assert np.asarray(results.total).ravel().tolist() == [4.0, 7.0, 301.0]
    assert np.asarray(results.first).ravel().tolist() == [3.0, 3.0, 1.0]


def test_unset_and_infinite_parameters_fail_the_trial_by_name():
    class Forgetful(cb.Model):
        value: cb.Param[float]

        @highs(planning())
        def plan(self, m):
            for p in range(PRODUCTS):
                for t in range(DAYS):
                    if (p, t) != (2, 1):
                        m.need[p, t] = 1.0
            if self.value > 0:
                m.need[2, 1] = self.value

        @cb.process
        def run(self):
            self.plan()

    model = Forgetful()
    model.value = cb.sweep(0.0, float("inf"), 1.0)
    failures = cb.Experiment(model).run().failures()
    assert [f.reason for f in failures] == [
        "Forgetful.plan: need[2, 1] has no value: set it in the method",
        "Forgetful.plan: need[2, 1] is infinite"]


def body_error(fill=None, use=None):
    def nothing(self, m):
        pass

    def call(self):
        self.plan()

    model = type("Wrong", (cb.Model,), {
        "__module__": __name__, "plan": highs(planning())(fill or nothing),
        "run": cb.process(use or call)})
    with pytest.raises(ModelCompileError) as caught:
        cb.Experiment(model()).run()
    return str(caught.value)


def test_mistakes_while_filling_in_are_compile_errors():
    def misspelled(self, m):
        m.neeed[0, 0] = 1.0
    assert "no parameter or variable 'neeed'" in body_error(misspelled)

    def writes_variable(self, m):
        m.make[0, 0] = 1.0
    assert "make is a variable, which the solver chooses" in body_error(writes_variable)

    def reads_objective(self, m):
        m.rent = m.objective
    assert "read objective from the plan" in body_error(reads_objective)

    def solves(self, m):
        m.solve()
    assert "solved when the method ends" in body_error(solves)

    def wrong_dimensions(self, m):
        m.need[0] = 1.0
    assert "need takes 2 indices, got 1" in body_error(wrong_dimensions)

    def whole(self, m):
        m.need = 1.0
    assert "need is indexed: assign its elements" in body_error(whole)

    def fractional(self, m):
        m.need[0.5, 1] = 1.0
    assert "index with integers" in body_error(fractional)


def test_mistakes_while_reading_the_plan_are_compile_errors():
    def writes(self):
        plan = self.plan()
        plan.need[0, 0] = 1.0
    assert "a plan is read-only" in body_error(use=writes)

    def writes_scalar(self):
        plan = self.plan()
        plan.rent = 1.0
    assert "a plan is read-only" in body_error(use=writes_scalar)

    def passes_the_problem(self):
        self.plan(1.0)
    assert "takes 0 to 0 arguments" in body_error(use=passes_the_problem)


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
    (lambda m: setattr(m, "status", pyo.Var()), "belongs to the plan"),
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
    model = make_small(solver)
    assert np.asarray(run(model).x)[0, 0] == 4.0


def test_method_declarations():
    def declare(method, base=cb.Model):
        return type("Declared", (base,), {"__module__": __name__, "plan": method})()

    with pytest.raises(ModelDefinitionError, match="the parameter after self is the problem"):
        cb.Experiment(declare(small()(lambda self: None)))

    def returns(self, m) -> float:
        return 1.0
    with pytest.raises(ModelDefinitionError, match="leave out the return annotation"):
        cb.Experiment(declare(small()(returns)))

    def untyped(self, m, day):
        pass
    with pytest.raises(ModelDefinitionError, match="annotate parameter 'day'"):
        cb.Experiment(declare(small()(untyped)))

    base = type(make_small())

    def plan(self, m):
        pass
    with pytest.raises(ModelDefinitionError, match="same parameters and variables"):
        cb.Experiment(declare(highs(planning())(plan), base))
    with pytest.raises(ModelDefinitionError, match="must also be decorated with @cb.solvers"):
        cb.Experiment(declare(plan, base))

    with pytest.raises(TypeError, match="override it in a subclass"):
        base().plan = small()


def test_spawned_models_cannot_have_a_solver_method_but_can_call_one():
    class Holder(cb.Model):
        @small()
        def plan(self, m):
            pass

    class Parent(cb.Model):
        @cb.process
        def run(self):
            cb.spawn(Holder)

    with pytest.raises(ModelCompileError, match="Holder.plan: a spawned model cannot have"):
        cb.Experiment(Parent()).run()

    class Job(cb.Model):
        owner: cb.Ref["Owner"]

        @cb.process
        def run(self):
            self.owner.x = self.owner.plan(6.0).x
            cb.release(self)

    class Owner(cb.Model):
        x: cb.Output[float]

        @small()
        def plan(self, m, a: float):
            m.a = a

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
    model = make_small(highs(m))
    model.a, model.b = cb.sweeps([0.0, 1.0, 7.0, 1.0], [-2.0, -2.0, 3.0, 10.0])
    result = run(model)
    np.testing.assert_allclose(np.asarray(result.x).ravel(), [0, 1, 1, np.nan])
    np.testing.assert_allclose(np.asarray(result.value).ravel(), [0, 5, 2, np.nan])


def test_describe_diagram_and_lifetime():
    problem = small(node_limit=7)

    class Stocked(cb.Model):
        shelf: cb.Container
        x: cb.Output[float]

        @problem
        def plan(self, m, extra: float):
            self.shelf.put(1)
            m.a = extra

        @cb.process
        def run(self):
            self.x = self.plan(1.0).x

    model = Stocked()
    row = next(r for r in cb.Experiment(model).describe() if r["field"] == "plan")
    assert row["kind"] == "solver" and row["source"]["node_limit"] == 7
    from cimba import diagrams
    graph = diagrams.process_graph(model)
    assert any(edge.label == "put" for edge in graph.edges)
    assert diagrams.structure(model) is not None
    assert np.asarray(run(model).x)[0, 0] == 1.0


def test_host_code_cannot_solve():
    with pytest.raises(RuntimeError, match="compiled model code"):
        make_small().plan()


def test_a_class_can_be_redefined_with_other_fields():
    """As in a notebook: the same names, but the state sits elsewhere."""
    def define(extra):
        class Cell(cb.Model):
            if extra:
                before: cb.Param[float] = 7.0
                other: cb.Param[float] = 8.0
            x: cb.Output[float]

            @small()
            def plan(self, m):
                m.a = 3.0

            @cb.process
            def run(self):
                self.x = self.plan().x

        return Cell

    classes = [define(False), define(True), define(False)]      # all stay alive
    for cell in classes:
        assert np.asarray(run(cell()).x)[0, 0] == 3.0
