"""Public declarations, compiled expressions and host usage checked by Pyright."""

from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing_extensions import assert_type

import numpy as np

import cimba as cb
from cimba.results import InputRecord


class Station(cb.Model):
    scale: cb.Param[float] = 1.0
    count: cb.Output[int] = 0
    work: cb.Input[float] = cb.inputs.dist.exponential(mean=2)
    by_case: cb.IndexedInput[float] = cb.IndexedInput(size=3)
    demand: cb.Series[int] = cb.Series(step=1)
    visits: cb.Array[int] = cb.Array(3)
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
        assert_type(model.selected.by_case[0], float)
        assert_type(model.selected.demand.now(), int)
        assert_type(model.selected.buffer.get(), int)
        assert_type(model.selected.visits[0], int)
        assert_type(cb.random.bernoulli(0.5), bool)
    study = cb.Experiment(model, replications=4, window=cb.Window(duration=20))
    assert_type(study.run(workers=1), cb.Results)
    output = study.only(trials=[3, 0, 3])
    check_replay(output[model.selected].work)
    return output


def check_replay(record: InputRecord) -> None:
    assert_type(record.rows(0, 0), np.ndarray)
    assert_type(record.prefix(0, 0), np.ndarray)
    assert_type(record.realization(0, 0), cb.inputs.TraceSource)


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


def bind(station: Station) -> None:
    single = cb.inputs.generated(Single())
    panel = cb.inputs.generated(Joint(), columns=("demand", "work"), length=24)
    assert_type(single, cb.inputs.ScenarioSource)
    assert_type(panel, cb.inputs.ScenarioColumns)
    station.by_case = single
    station.work = panel["work"]
    station.demand = panel["demand"]
