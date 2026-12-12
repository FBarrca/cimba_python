"""Public declarations, compiled expressions and host usage checked by Pyright."""

from typing import TYPE_CHECKING
from typing_extensions import assert_type

import numpy as np

import cimba as cb
from cimba.results import InputRecord


class Station(cb.Model):
    scale: cb.Param[float] = 1.0
    count: cb.Output[int] = 0
    work: cb.Input[float] = cb.inputs.dist.exponential(mean=2)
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
