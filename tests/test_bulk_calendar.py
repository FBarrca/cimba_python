import gc
import weakref

import numpy as np
import pytest
import cimba as cb
from cimba.calendars import WorkingCalendar


class Bulk(cb.Model):
    data: cb.Dataset
    count: cb.Output[int]
    mean: cb.Output[float]

    @cb.process
    def run(self):
        self.data.reserve(3)
        self.data.record_many(())
        self.data.record_many((1, 2.5, -4))
        self.data.record_many(np.array([7.0, 8.0]))
        self.count = self.data.sample_count()
        self.mean = self.data.sample_mean()


def test_bulk_capture_lifetime():
    model = Bulk()
    model.data = cb.Dataset()
    model.data.capture()
    result = cb.Experiment(model, replications=2).run(workers=2)
    values = result[model].data.trial(0, 0)[1]
    assert result[model].count[0, 0] == 5
    assert result[model].mean[0, 0] == pytest.approx(2.9)
    owner = weakref.ref(values.base._capture_owner)
    view = values[1:]
    del values, result
    gc.collect()
    np.testing.assert_array_equal(view, [2.5, -4, 7, 8])
    assert not view.flags.writeable
    assert owner() is not None
    del view
    gc.collect()
    assert owner() is None


class CalendarTrial(cb.Model):
    calendar: WorkingCalendar
    starts: cb.Array[float]
    durations: cb.Array[float]
    out: cb.Dataset

    @cb.process
    def run(self):
        for i in range(len(self.starts)):
            start = self.starts[i]
            end = self.calendar.add_work(start, self.durations[i])
            self.out.record_many((self.calendar.next_available(start), end,
                                  self.calendar.work_between(start, end)))


def reference(when, duration, intervals, period):
    cycle = np.floor(when / period) * period
    while True:
        for a, b in intervals:
            if cycle + b <= when:
                continue
            start = max(when, cycle + a)
            if duration <= cycle + b - start:
                return start + duration
            duration -= cycle + b - start
        cycle += period


def test_calendar_boundaries_and_many_periods():
    intervals = [(1, 3), (4, 6)]
    rng = np.random.default_rng(42)
    starts = np.r_[[-10, -4, -1, 0, 1, 3, 4, 6, 9, 10], rng.uniform(-100, 100, 100)]
    durations = np.r_[[0, 0, 2, 4, 4, 0, 8, 0, 40000, 3], rng.uniform(0, 100, 100)]
    model = CalendarTrial()
    model.calendar = WorkingCalendar.from_intervals(intervals, period=10)
    model.starts, model.durations = cb.Array(starts.tolist()), cb.Array(durations.tolist())
    model.out = cb.Dataset()
    model.out.capture()
    rows = cb.Experiment(model).run(workers=1)[model].out.trial(0, 0)[1].reshape(-1, 3)
    np.testing.assert_allclose(rows[:, 0], [reference(t, 0, intervals, 10) for t in starts])
    np.testing.assert_allclose(rows[:, 1], [reference(t, d, intervals, 10) for t, d in zip(starts, durations)])
    np.testing.assert_allclose(rows[:, 2], durations, atol=1e-10)


@pytest.mark.parametrize('intervals,period', [([], 10), ([(0, 2), (1, 3)], 10), ([(0, 11)], 10), ([(0, 1)], 0)])
def test_invalid_calendar(intervals, period):
    with pytest.raises(ValueError):
        WorkingCalendar.from_intervals(intervals, period=period)


class Rebound(cb.Model):
    factor: float = 1.0
    values: cb.Array[float]
    out: cb.Dataset

    @cb.process
    def run(self):
        for i in range(len(self.values)):
            self.out.record(self.factor * self.values[i] + cb.random.uniform())


def test_run_bindings_do_not_mutate_experiment():
    model = Rebound()
    model.values = cb.Array([1.0, 2.0])
    model.out = cb.Dataset()
    model.out.capture()
    experiment = cb.Experiment(model)
    first = experiment.run(seed=3)
    changed = experiment.run(seed=3, bindings={(model, 'factor'): 2.0,
                                   (model, 'values'): cb.Array([3.0, 4.0])})
    again = experiment.run(seed=3)
    np.testing.assert_array_equal(first[model].out.trial(0, 0)[1], again[model].out.trial(0, 0)[1])
    np.testing.assert_allclose(changed[model].out.trial(0, 0)[1] - first[model].out.trial(0, 0)[1], [5, 6])
    with pytest.raises(ValueError):
        experiment.run(bindings={(model, 'values'): cb.Array([1.0])})
    with pytest.raises(ValueError):
        experiment.run(bindings={(model, 'out'): cb.Dataset()})
