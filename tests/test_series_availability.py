import numpy as np
import pytest

import cimba as cb
from cimba.schema import ModelDefinitionError


class Daily(cb.Model):
    demand: cb.Series[float] = cb.Series(step=1, available_after=0.5)
    plan: cb.Series[float] = cb.Series(step=1)
    time: cb.Param[float] = 0.5
    later: cb.Param[bool] = False
    observed: cb.Output[float]

    @cb.process
    def review(self):
        cb.hold(self.time)
        if self.later:
            self.observed = self.demand.at(1.0)
        else:
            self.observed = self.demand.now() + self.demand.at(0)
        self.observed += self.plan.at(2)


@pytest.mark.parametrize("source", [
    cb.inputs.trace([10, 20, 30]),
    cb.inputs.dist.normal(),
    cb.inputs.generated(lambda rng, n: rng.choice([10, 20], size=n), length=3),
])
def test_unreleased_values_fail_before_consumption(source):
    model = Daily()
    model.demand = source
    model.plan = cb.inputs.trace([1, 2, 3])
    model.time, model.later = cb.sweeps([0.25, 0.5, 0.5, 1.5, 1.5],
                                        [False, False, True, True, False])
    out = cb.Experiment(model, replications=3).run(workers=3)
    assert out.failed[:, 0].tolist() == [True, False, True, False, False]
    assert "demand: bucket 1 unavailable at time 0.5 until 1.5" in out.failure_reasons[2, 0]
    assert out[model].demand.consumed[:, 0].tolist() == [0, 1, 0, 2, 2]
    first, second = out[model].demand.prefix(4, 0)
    np.testing.assert_allclose(out[model].observed[[1, 3, 4], 0],
                               [2 * first + 3, second + 3, first + second + 3])


@pytest.mark.parametrize("delay", [-0.01, np.inf, np.nan, True, "late"])
def test_bad_delays(delay):
    with pytest.raises(ValueError, match="available_after"):
        cb.Series(step=2, available_after=delay)


def test_spawned_series_uses_its_own_release_time_and_origin():
    class Reading(cb.Model):
        orders: cb.Series[int] = cb.Series(step=2, origin=1, available_after=0)

        @cb.process
        def read(self):
            self.orders.at(3.0)

    class Owner(cb.Model):
        orders: cb.Series[int] = cb.Series(step=1)
        time: cb.Param[float]

        @cb.process
        def open(self):
            cb.hold(self.time)
            cb.spawn(Reading, orders=self.orders)

    model = Owner()
    model.orders = cb.inputs.trace([1, 2])
    model.time = cb.sweep(2.5, 3.0)
    results = cb.Experiment(model).run()
    assert results.failed[:, 0].tolist() == [True, False]
    assert "until 3" in results.failure_reasons[0, 0]


def test_decimal_release_accepts_roundoff_but_rejects_early_reads():
    class Observations(cb.Model):
        readings: cb.Series[float] = cb.Series(step=0.1, available_after=0.1)
        time: cb.Param[float]
        value: cb.Output[float]

        @cb.process
        def read(self):
            cb.hold(self.time)
            self.value = self.readings.at(0.2)

    model = Observations()
    model.readings = cb.inputs.trace([11, 22, 33])
    model.time = cb.sweep(0.29999, 0.3 - 1e-12, 0.3, 0.1 + 0.2, 0.31)
    out = cb.Experiment(model).run(workers=2)
    assert out.failed[:, 0].tolist() == [True, True, False, False, False]
    assert "bucket 2 unavailable" in out.failure_reasons[0, 0]
    assert out[model].readings.consumed[:, 0].tolist() == [0, 0, 3, 3, 3]
    assert out[model].value[2:, 0].tolist() == [33, 33, 33]


def test_decimal_bucket_selection_agrees_with_zero_delay_and_shifted_origin():
    class Schedule(cb.Model):
        plan: cb.Series[int] = cb.Series(step=0.1)
        readings: cb.Series[int] = cb.Series(step=0.1, origin=0.1, available_after=0)
        time: cb.Param[float]
        planned: cb.Output[int]
        observed: cb.Output[int]

        @cb.process
        def read(self):
            cb.hold(self.time)
            self.planned = self.plan.at(self.time)
            self.observed = self.readings.now()

    model = Schedule()
    model.plan = cb.inputs.trace([0, 1, 2, 3])
    model.readings = cb.inputs.trace([1, 2, 3])
    model.time = cb.sweep(0.3 - 1e-12, 0.3, 0.1 + 0.2)
    out = cb.Experiment(model).run(on_failure="raise")
    assert out[model].planned[:, 0].tolist() == [2, 3, 3]
    assert out[model].observed[:, 0].tolist() == [2, 3, 3]


def test_repeated_decimal_holds_reach_the_release_time():
    class Periodic(cb.Model):
        readings: cb.Series[int] = cb.Series(step=0.1, available_after=0.1)
        total: cb.Output[int] = 0

        @cb.process
        def read(self):
            for i in range(1000):
                cb.hold(0.1)
                self.total += self.readings.at(i * 0.1)

    model = Periodic()
    model.readings = cb.inputs.trace(range(1, 1001))
    out = cb.Experiment(model).run(on_failure="raise")
    assert out[model].total[0, 0] == 500500
    assert out[model].readings.consumed[0, 0] == 1000


@pytest.mark.parametrize("origin, step, delay, early", [
    (0.0, 1e-18, 1e-18, 0.9e-18),
    (1e12, 1.0, 0.25, 1e12 + 0.2499),
    (1e12, 1e6, 0.001, 1e12 + 0.0005),
])
def test_tolerance_does_not_expose_unreleased_values(origin, step, delay, early):
    class Observations(cb.Model):
        readings: cb.Series[float] = cb.Series(step=step, origin=origin, available_after=delay)
        time: cb.Param[float]

        @cb.process
        def read(self):
            cb.hold(self.time)
            self.readings.at(origin)

    model = Observations()
    model.readings = cb.inputs.trace([1])
    model.time = cb.sweep(early, origin + delay)
    out = cb.Experiment(model).run()
    assert out.failed[:, 0].tolist() == [True, False]
    assert "bucket 0 unavailable" in out.failure_reasons[0, 0]
    assert out[model].readings.consumed[:, 0].tolist() == [0, 1]


def test_decimal_window_requires_exactly_the_buckets_it_spans():
    class Schedule(cb.Model):
        plan: cb.Series[int] = cb.Series(step=0.1)
        value: cb.Output[int]

        @cb.process
        def read(self):
            cb.hold(0.2)
            self.value = self.plan.now()

    model = Schedule()
    model.plan = cb.inputs.trace([1, 2, 3])
    for end in (0.3, 0.1 + 0.2):
        out = cb.Experiment(model, window=cb.Window(duration=end)).run(on_failure="raise")
        assert out[model].value[0, 0] == 3
    with pytest.raises(ModelDefinitionError, match="needs 4"):
        cb.Experiment(model, window=cb.Window(duration=0.3 + 1e-12)).run()
