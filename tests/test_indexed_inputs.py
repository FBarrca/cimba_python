"""Entity-specific work is stable under reordering, repeated reads and spawning."""

import numpy as np
import pytest

import cimba as cb
from cimba import inputs
from cimba.compiler import ModelCompileError


class Desk(cb.Model):
    work: cb.IndexedInput[float] = cb.IndexedInput(size=3)
    backwards: cb.Param[bool] = False
    first_case: cb.Output[float]
    total: cb.Output[float] = 0.0
    check: cb.Output[float]

    @cb.function
    def workload(self, index: int) -> float:
        return self.work[index]

    @cb.process
    def handle(self):
        for i in range(3):
            case = 2 - i if self.backwards else i
            amount = self.workload(case)
            if case == 0:
                self.first_case = amount
            self.total += amount
        self.check = self.work[0] + self.work[1] + self.work[2]


def test_indexed_inputs_pair_cases_across_policies_without_recompilation():
    for source in (inputs.trace([5, 25, 35]), inputs.dist.gamma(shape=2, scale=5),
                   inputs.generated(lambda rng, n: rng.choice([5, 25, 35], size=n))):
        desk = Desk()
        desk.work = source
        desk.backwards = cb.sweep(False, True)
        result = cb.Experiment(desk, replications=10, seed=17).run(workers=3, on_failure="raise")
        if not isinstance(source, inputs.TraceSource):
            assert result.meta.compile.misses == 0
        out = result[desk]
        np.testing.assert_array_equal(out.first_case[0], out.first_case[1])
        np.testing.assert_allclose(out.total.values, out.check.values)
        np.testing.assert_array_equal(out.work.consumed, 3)
        for rep in range(10):
            row = out.work.rows(0, rep)
            assert out.first_case[1, rep] == row[0]
            assert out.check[1, rep] == sum(row)


class Lookup(cb.Model):
    values: cb.IndexedInput[int] = cb.IndexedInput(size=3)
    flags: cb.IndexedInput[bool] = cb.IndexedInput(size=4)
    index: cb.Param[int] = 1
    result: cb.Output[int]
    enabled: cb.Output[bool]

    @cb.process
    def read(self):
        self.result = self.values[self.index]
        self.enabled = self.flags[3]


def test_typed_bounds_apply_even_when_backing_source_is_longer():
    model = Lookup()
    model.values = inputs.trace([7, 9, 8, 10])
    model.flags = inputs.trace([0, 1], on_exhausted="wrap")
    model.index = cb.sweep(-1, 0, 1, 2, 3)
    results = cb.Experiment(model).run(workers=1)
    assert results.failed[:, 0].tolist() == [True, False, False, False, True]
    for i, index in [(0, -1), (4, 3)]:
        assert f"lookup.values[{index}]" in results.failure_reasons[i, 0]
    np.testing.assert_array_equal(results[model].result[1:4, 0], [7, 9, 8])
    np.testing.assert_array_equal(results[model].enabled[1:4, 0], True)


@pytest.mark.parametrize("size", [0, -2, 3.5, True, 2**63])
def test_invalid_indexed_size(size):
    with pytest.raises(ValueError, match="size"):
        cb.IndexedInput(size=size)


def test_wrong_access_is_a_compile_error():
    class Sequence(cb.Model):
        values: cb.Input[float] = inputs.trace([2.0])

        @cb.process
        def wrong(self):
            self.values.at(0.0)

    class Timed(cb.Model):
        values: cb.Series[float] = cb.Series(step=1)

        @cb.process
        def wrong(self):
            self.values.next()

    class Indexed(cb.Model):
        values: cb.IndexedInput[float] = cb.IndexedInput(size=1)

        @cb.process
        def wrong(self):
            self.values[0.5]

    class Literal(cb.Model):
        values: cb.Input[float]

        @cb.process
        def wrong(self):
            self.values[0]

    for model in (Sequence(), Timed(), Indexed(), Literal()):
        model.values = inputs.trace([2.0])
        with pytest.raises(ModelCompileError, match="wrong"):
            cb.Experiment(model).run()


class Customer(cb.Model):
    owner: cb.Ref["Queue"]
    index: cb.Param[int]

    @cb.process
    def serve(self):
        self.owner.total += self.owner.times[self.index]
        cb.release(self)


class Queue(cb.Model):
    times: cb.IndexedInput[float] = cb.IndexedInput(size=3)
    total: cb.Output[float] = 0.0

    @cb.process
    def arrivals(self):
        for i in range(3):
            cb.spawn(Customer, owner=self, index=2-i)


def test_access_parent_indexed_input_from_spawn():
    m = Queue()
    m.times = inputs.dist.uniform()
    out = cb.Experiment(m, replications=4).run(workers=2, on_failure="raise")[m]
    for rep in range(4):
        assert out.total[0, rep] == pytest.approx(sum(out.times.rows(0, rep)))


def test_input_declarations_require_scalar_elements_and_geometry():
    class MissingSize(cb.Model):
        values: cb.IndexedInput[float]

    class MissingStep(cb.Model):
        values: cb.Series[float]

    class WrongType(cb.Model):
        values: cb.IndexedInput[str] = cb.IndexedInput(size=1)

    for model, error in ((MissingSize, "size missing"), (MissingStep, "step missing"),
                         (WrongType, "float, int or bool")):
        with pytest.raises(ValueError, match=error):
            instance = model()
            instance.values = inputs.trace([1])
            cb.Experiment(instance)
