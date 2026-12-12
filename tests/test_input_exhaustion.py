"""Regression cases for stopping callbacks and extending the correct row."""

import numpy as np
import pytest

import cimba as cb
from cimba import inputs


class Stop(cb.Model):
    work: cb.Input[float] = inputs.trace([4.0], on_exhausted="end_trial")
    when: cb.Param[int] = 0
    reads: cb.Output[int] = 0
    total: cb.Output[float] = 0.0
    ends: cb.Output[int] = 0
    late: cb.Output[int] = 0

    @cb.function
    def read(self) -> None:
        for i in range(2):
            self.total += self.work.next()
            self.reads += 1
        self.late += 1

    @cb.on_start
    def start(self):
        if self.when == 0:
            self.read()
        if self.when == 1:
            cb.schedule(self.event, 1.0)
            cb.schedule(self.event, 2.0)

    @cb.event
    def event(self):
        self.read()

    @cb.process
    def process(self):
        if self.when == 2:
            self.read()
        if self.when < 3:
            cb.hold(3.0)
            self.late += 1

    @cb.on_end
    def finish(self):
        self.ends += 1
        if self.when == 3:
            self.read()

    @cb.on_end
    def finish_too(self):
        self.ends += 1


def test_end_trial_never_returns_an_exhaustion_sentinel():
    model = Stop()
    model.when = cb.sweep(0, 1, 2, 3)
    result = cb.Experiment(model, replications=10).run(workers=3, on_failure="raise")
    out = result[model]
    np.testing.assert_array_equal(out.total.values, 4)
    np.testing.assert_array_equal(out.reads.values, 1)
    np.testing.assert_array_equal(out.late.values, 0)
    np.testing.assert_array_equal(out.ends.values, 2)


def test_positional_read_can_end_a_scheduled_callback():
    class Timed(cb.Model):
        day: cb.Series[float] = cb.Series(step=1)
        case: cb.IndexedInput[float] = cb.IndexedInput(size=3)
        indexed: cb.Param[bool] = False
        total: cb.Output[float] = 0.0
        ended: cb.Output[int] = 0

        @cb.on_start
        def start(self):
            cb.schedule(self.read, 1.0)
            cb.schedule(self.read, 2.0)

        @cb.event
        def read(self):
            self.total += self.case[0] + self.day.at(0)
            self.total += self.case[2] if self.indexed else self.day.now()

        @cb.on_end
        def finish(self):
            self.ended += 1

    model = Timed()
    model.indexed = cb.sweep(False, True)
    model.day = model.case = inputs.trace([4.0], on_exhausted="end_trial")
    out = cb.Experiment(model, replications=6).run(workers=3, on_failure="raise")[model]
    np.testing.assert_array_equal(out.ended, 1)
    np.testing.assert_array_equal(out.total, 8)
    np.testing.assert_array_equal(out.day.consumed, 1)
    np.testing.assert_array_equal(out.case.consumed, 1)


class Child(cb.Model):
    owner: cb.Ref["Owner"]
    work: cb.Input[float]

    @cb.process
    def consume(self):
        for i in range(3):
            self.owner.total += self.work.next()
        cb.release(self)


class Owner(cb.Model):
    work: cb.Input[float]
    spare: cb.Input[float]
    total: cb.Output[float] = 0.0
    finished: cb.Output[int] = 0

    @cb.process
    def launch(self):
        cb.spawn(Child, owner=self, work=self.work)

    @cb.on_end
    def finish(self):
        self.finished += 1


@pytest.mark.parametrize("policy", ["extend", "end_trial"])
def test_spawned_read_has_an_originating_binding(policy):
    owner = Owner()
    owner.work = inputs.row_source("custom", [1], lambda rng, n: np.arange(1, n + 1),
                                   length_hint=2, on_exhausted=policy)
    owner.spare = inputs.row_source("unused", [1], lambda rng, n: np.ones(n),
                                    length_hint=2, max_length=2)
    result = cb.Experiment(owner, replications=4).run(workers=2, on_failure="raise")
    np.testing.assert_array_equal(result[owner].total.values, 6 if policy == "extend" else 3)
    np.testing.assert_array_equal(result[owner].spare.extended, 0)
    np.testing.assert_array_equal(result[owner].work.extended, int(policy == "extend"))
    np.testing.assert_array_equal(result[owner].finished.values, 1)


class LookAhead(cb.Model):
    days: cb.Series[float] = cb.Series(step=1.0)
    index: cb.Param[int] = 5
    value: cb.Output[float]

    @cb.process
    def consume(self):
        self.value = self.days.at(self.index)


@pytest.mark.parametrize("index,limit", [(5, 6), (65536, None)])
def test_grow_to_requested_bucket_within_limit(index, limit):
    m = LookAhead()
    m.index = index
    m.days = inputs.row_source("days", [1], lambda rng, n: np.arange(n),
                               length_hint=4, max_length=limit)
    out = cb.Experiment(m).run(workers=1, on_failure="raise")[m]
    assert out.value[0, 0] == index
    assert out.days.extended[0, 0] == 1
