"""Captured native series survive entity teardown as read-only results."""

import ctypes
from unittest.mock import Mock

import numpy as np
import pytest

import cimba as cb
from cimba import inputs
from cimba.engine.library import load
from cimba.engine.runtime import CaptureBatch


class Captured(cb.Model):
    stock: cb.Container
    observations: cb.Dataset

    @cb.process
    def act(self):
        cb.hold(1.0)
        self.stock.put(2)
        self.observations.record(4.0)
        cb.hold(1.0)
        self.stock.get(1)
        self.observations.record(6.0)


def test_entity_capture():
    model = Captured()
    model.stock = cb.Container()
    model.observations = cb.Dataset()
    model.stock.capture()
    model.observations.capture()
    result = cb.Experiment(model, replications=2,
                           window=cb.Window(duration=3)).run(workers=1)
    times, values = result[model].stock.trial(0, 0)
    assert 2.0 in values
    assert times.shape == values.shape
    native = np.ctypeslib.as_array((ctypes.c_double * 1)()).dtype
    assert times.dtype.byteorder == values.dtype.byteorder == native.byteorder
    assert not values.flags.writeable
    dataset_times, dataset_values = result[model].observations.trial(0, 1)
    assert dataset_times.size == 0
    assert dataset_values.tolist() == [4.0, 6.0]
    assert not dataset_values.flags.writeable


class ChunkedCapture(cb.Model):
    draw: cb.Input[float] = inputs.generated(lambda rng, n: rng.choice([2., 4.], size=n), length=1)
    observations: cb.Dataset

    @cb.process
    def act(self):
        self.observations.record(self.draw.next())


def test_capture_survives_input_chunks():
    model = ChunkedCapture()
    model.observations = cb.Dataset()
    model.observations.capture()
    result = cb.Experiment(model, replications=3).run(
        workers=1, input_memory=8)
    assert result.meta["chunks"] == 3
    for replication in range(3):
        _, values = result[model].observations.trial(0, replication)
        assert values.size == 1
        assert values[0] in (2.0, 4.0)


class ExtendingCapture(cb.Model):
    draws: cb.Param[int]
    source: cb.Input[float]
    observed: cb.Dataset = cb.Dataset()

    @cb.process
    def consume(self):
        for _ in range(self.draws):
            self.observed.record(self.source.next())


@pytest.fixture
def releases(monkeypatch):
    library = load()
    release = Mock(wraps=library.cpy_capture_release)
    monkeypatch.setattr(library, "cpy_capture_release", release)
    return release


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("error", ["exception", "shape", "prefix"])
def test_extension_error_releases_successful_siblings(releases, workers, error):
    def draw(rng, length):
        if length == 1:
            return np.zeros(1)
        if error == "exception":
            raise ValueError("generator failed")
        if error == "shape":
            return np.zeros(1)
        return np.ones(length)

    model = ExtendingCapture()
    model.draws = cb.sweep(1, 2)
    model.source = inputs.row_source("test", [1], draw, length_hint=1)
    model.observed.capture()
    kind, message = {"exception": (ValueError, "generator failed"),
                     "shape": (inputs.InputError, "invalid row"),
                     "prefix": (RuntimeError, "prefix-stable")}[error]
    with pytest.raises(kind, match=message):
        cb.Experiment(model, replications=16).run(workers=workers)
    assert releases.call_count == 16
    assert len({call.args[0] for call in releases.call_args_list}) == 16


@pytest.mark.parametrize("fail_at", [0, 3, 7])
def test_partial_capture_copy_releases_every_header_once(monkeypatch, releases, fail_at):
    model = Captured()
    model.observations = cb.Dataset()
    model.observations.capture()
    original = CaptureBatch._read_trial

    def read_trial(batch, address):
        if releases.call_count == fail_at:
            raise MemoryError("interrupted copy")
        return original(batch, address)

    monkeypatch.setattr(CaptureBatch, "_read_trial", read_trial)
    with pytest.raises(MemoryError, match="interrupted copy"):
        cb.Experiment(model, replications=8).run(workers=2)
    assert releases.call_count == 8
    assert len({call.args[0] for call in releases.call_args_list}) == 8


@pytest.mark.parametrize("workers", [1, 4])
def test_successful_retries_release_every_capture_once(releases, workers):
    model = ExtendingCapture()
    model.draws = cb.sweep(1, 2)
    model.source = inputs.row_source("test", [1], lambda rng, n: rng.random(n),
                                     length_hint=1)
    model.observed.capture()
    result = cb.Experiment(model, replications=16).run(workers=workers, on_failure="raise")
    assert result.meta.extensions == 16
    assert releases.call_count == 32
    assert len({call.args[0] for call in releases.call_args_list}) == 32


class Queued(cb.Model):
    stock: cb.Container = cb.Container(initial=7)
    fifo: cb.Store[int] = cb.Store()
    observations: cb.Dataset = cb.Dataset()
    ranked: cb.PriorityStore[int] = cb.PriorityStore()
    size: cb.Input[float] = inputs.row_source(
        "queue", [1], lambda rng, n: rng.random(n), length_hint=1, tag="queue")
    limit: cb.Input[float] = inputs.trace([1])
    total: cb.Output[int] = 0

    @cb.process
    def move(self):
        choice = self.size.next()
        count = 700 if choice < 0.5 else 3000
        self.total = self.stock.level()
        for i in range(count):
            self.fifo.put(i)
            self.ranked.put(i, priority=1)
            self.observations.record(i)
            self.total += self.fifo.get() + self.ranked.get()
        cb.hold(1.0)
        if choice < 0.1:
            self.limit.next()
            self.limit.next()


@pytest.mark.parametrize("fifo,ranked", [(True, False), (False, True), (True, True)])
def test_queue_reservations_grow_and_reset_across_chunks(fifo, ranked):
    model = Queued()
    queues = tuple(name for name, enabled in (("fifo", fifo), ("ranked", ranked)) if enabled)
    for name in queues:
        getattr(model, name).capture()
    model.observations.capture()
    experiment = cb.Experiment(model, replications=2, seeds=np.array([2, 0]))
    first = experiment.run(workers=1, input_memory=8)
    assert first.meta.chunks == 2
    for name in queues:
        signal = getattr(first[model], name)
        small, large = (signal.trial(0, i)[1].size for i in range(2))
        assert large > 2 * small > 2048
        table = experiment._groups[0].reserved
        index = next(i for i, key in table.captures if key == (model, name))
        assert table.entities["history_reserve"][index] == small

    # A repeat can outgrow the previous reservation. Earlier results stay detached.
    experiment.seeds[:] = 0
    repeat = experiment.run(workers=2)
    assert not repeat.failed.any()
    for name in (*queues, "observations"):
        for earlier, later in zip(getattr(first[model], name).trial(0, 1),
                                  getattr(repeat[model], name).trial(0, 0)):
            assert earlier.tobytes() == later.tobytes()
            assert not earlier.flags.writeable and not later.flags.writeable
    assert repeat[model].total[0, 0] == 7 + 3000 * 2999

    # An abandoned trial does not publish a partial history or leave a stale hint.
    experiment.seeds[0] = 9
    failed = experiment.run(workers=2)
    assert failed.failed.tolist() == [[True, False]]
    table = experiment._groups[0].reserved
    for index in table.queues:
        assert table.entities["history_reserve"][index] == 0
    for name in queues:
        assert getattr(failed[model], name).trial(0, 0)[1].size == 0
    experiment.seeds[0] = 2
    again = experiment.run(workers=1)
    np.testing.assert_array_equal(again[model].total, first[model].total)


def test_only_requested_series_are_copied(monkeypatch):
    from cimba.engine import runtime

    model = Queued()
    model.ranked.capture()
    copy = Mock(wraps=runtime._copy_samples)
    monkeypatch.setattr(runtime, "_copy_samples", copy)
    result = cb.Experiment(model, seeds=np.array([2])).run(workers=1)
    assert copy.call_count == 2
    assert not hasattr(result[model], "fifo")
    assert result[model].ranked.trial(0, 0)[1].size > 1024
