"""Public declarations, compiled expressions and host usage checked by Pyright."""

from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing_extensions import assert_type

import numpy as np

import cimba as cb
from cimba.results import InputRecord, TrialFailure

if TYPE_CHECKING:
    from pyomo.environ import ConcreteModel


class Station(cb.Model):
    scale: cb.Param[float] = 1.0
    count: cb.Output[int] = 0
    work: cb.Input[float] = cb.inputs.dist.exponential(mean=2)
    by_case: cb.IndexedInput[float] = cb.IndexedInput(size=3)
    demand: cb.Series[int] = cb.Series(step=1)
    visits: cb.Array[int] = cb.Array(3)
    predictions: cb.Array[float] = cb.Array(3)
    buffer: cb.Store[int] = cb.Store()
    service: cb.Resource = cb.Resource(capacity=1)

    @cb.process
    def serve(self) -> None:
        self.buffer.put(cb.random.dice(0, 2))
        slot = self.buffer.get()
        self.visits[slot] += 1
        self.service.acquire()
        cb.hold(self.work.next() * self.scale)
        self.service.release()
        self.count += 1


class Plant(cb.Model):
    stations: list[Station]
    selected: cb.Ref[Station]

    def __init__(self) -> None:
        self.stations = [Station(), Station()]
        self.selected = self.stations[0]


def simulate(model: Plant) -> cb.Results:
    assert_type(model.selected, Station)
    assert_type(model.selected.scale, float)
    assert_type(model.selected.count, int)
    if TYPE_CHECKING:
        assert_type(model.selected.work.next(), float)
        assert_type(model.selected.work.fill(model.selected.predictions), None)
        assert_type(model.selected.work.predict(3, 0.5, True), float)
        assert_type(model.selected.work.predict_into(model.selected.predictions, model.selected.visits), None)
        assert_type(model.selected.work.predict_proba(model.selected.predictions, 1), None)
        assert_type(model.selected.work.predict(model.selected.visits, 0.5), float)
        # Older models with feature arguments remain type-correct.
        assert_type(model.selected.work.next(model.selected.visits), float)
        assert_type(model.selected.work.fill(model.selected.predictions, model.selected.visits), None)
        assert_type(model.selected.by_case[0], float)
        assert_type(model.selected.demand.now(), int)
        assert_type(model.selected.buffer.get(), int)
        assert_type(model.selected.visits[0], int)
        assert_type(cb.random.bernoulli(0.5), bool)
    study = cb.Experiment(model, replications=4, window=cb.Window(duration=20))
    assert_type(study.run(workers=1), cb.Results)
    output = study.only(trials=[3, (0, 0), 3])
    failures = output.failures()
    assert_type(failures, list[TrialFailure])
    if failures:
        assert_type(study.only(trials=failures), cb.Results)
    check_replay(output[model.selected].work)
    return output


def check_replay(record: InputRecord) -> None:
    assert_type(record.rows(0, 0), np.ndarray)
    assert_type(record.prefix(0, 0), np.ndarray)
    assert_type(record.realization(0, 0), cb.inputs.TraceSource)
    assert_type(record.requests(0, 0), tuple[cb.inputs.InputRequest, ...])


def check_statistics(cost: cb.Samples) -> None:
    assert_type(cost.mean(), np.ndarray)
    assert_type(cost.std(), np.ndarray)
    assert_type(cost.quantile(0.95), np.ndarray)
    summary = cost.summary()
    assert_type(summary, cb.SampleSummary)
    assert_type(summary.count, np.ndarray)
    assert_type(summary.mean, np.ndarray)
    assert_type(summary.std, np.ndarray)
    assert_type(summary.standard_error, np.ndarray)
    assert_type(summary.confidence_interval(0.95), tuple[np.ndarray, np.ndarray])
    paired = cost.compare(a=0, b=1)
    assert_type(paired, cb.PairedComparison)
    assert_type(paired.difference, float)
    assert_type(paired.confidence_interval(), tuple[float, float])


class Single:
    def generate(self, rng: np.random.Generator, length: int) -> np.ndarray:
        return rng.random(length)


class Joint:
    def generate_batch(self, rngs: Sequence[np.random.Generator], length: int) -> np.ndarray:
        return np.stack([rng.random((length, 2)) for rng in rngs])


def bind(station: Station, estimator: object) -> None:
    forecast = cb.inputs.sklearn(estimator)
    station.work = forecast
    assert_type(forecast.fingerprint, str)
    assert_type(cb.inputs.generated(lambda rng, n: rng.random(n)), cb.inputs.ScenarioSource)
    assert_type(cb.inputs.generated(lambda rng, n: rng.random((n, 2)), columns=("a", "b")),
                cb.inputs.ScenarioColumns)
    single = cb.inputs.generated(Single())
    panel = cb.inputs.generated(Joint(), columns=("demand", "work"), length=24)
    assert_type(single, cb.inputs.ScenarioSource)
    assert_type(panel, cb.inputs.ScenarioColumns)
    station.by_case = single
    station.work = panel["work"]
    station.demand = panel["demand"]


def planner(problem: "ConcreteModel") -> type[cb.Model]:
    class Factory(cb.Model):
        made: cb.Output[float]

        @cb.solvers.highs(problem, mip_gap=0.01, node_limit=1000)
        def plan(self, m, day: int):
            m.need[0, 1] = 4.0
            m.late_cost = day

        @cb.process
        def run(self) -> None:
            plan = self.plan(3)
            assert_type(plan, cb.solvers.Plan)
            assert_type(plan.status, cb.SolveStatus)
            assert_type(plan.objective, float)
            self.made = plan.make[0, 1]

    return Factory
