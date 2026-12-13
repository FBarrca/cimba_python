"""Bulk sequence reads and invalid prediction calls also work without ONNX."""

import numpy as np
import pytest

import cimba as cb
from cimba.compiler.classes import ModelCompileError


@pytest.mark.parametrize("scalar", [float, int, bool])
def test_fill_uses_the_same_sequence_and_conversion_as_next(scalar):
    class Draws(cb.Model):
        source: cb.Input[scalar]
        row: cb.Array[scalar] = cb.Array(3)
        empty: cb.Array[scalar] = cb.Array(0)
        first: cb.Output[float]
        total: cb.Output[float] = 0

        @cb.process
        def read(self):
            self.source.fill(self.empty)
            self.first = self.source.next()
            self.source.fill(self.row)
            for x in self.row:
                self.total += x

    model = Draws()
    model.source = cb.sweep(
        cb.inputs.trace([0, -2.5, 1.75], on_exhausted="wrap"),
        cb.inputs.dist.uniform(low=-5, high=5),
        cb.inputs.row_source("ones", [1], lambda rng, length: np.ones(length), length_hint=2),
    )
    result = cb.Experiment(model, seed=3, replications=4).run(workers=2, on_failure="raise")
    assert result.meta.extensions == 4
    assert "predictions" not in result.meta
    draws = result[model]
    assert (draws.source.consumed == 4).all()
    for point in range(3):
        for rep in range(4):
            first, *row = draws.source.prefix(point, rep)
            assert draws.first[point, rep] == scalar(first)
            assert draws.total[point, rep] == sum(map(scalar, row))


def test_fill_checks_integer_bounds_before_conversion():
    class Draws(cb.Model):
        source: cb.Input[int]
        row: cb.Array[int] = cb.Array(1)

        @cb.process
        def read(self):
            self.source.fill(self.row)

    model = Draws()
    model.source = cb.sweep(cb.inputs.trace([-2**63]), cb.inputs.trace([2**63]))
    result = cb.Experiment(model).run(workers=1)
    assert result.failed[:, 0].tolist() == [False, True]
    assert "outside integer range" in result.failure_reasons[1, 0]


@pytest.mark.parametrize("input_type, array_type", [
    (int, int), (bool, bool), (float, int), (int, float),
])
def test_predict_proba_requires_floating_point_storage(input_type, array_type):
    class Risk(cb.Model):
        source: cb.Input[input_type] = cb.inputs.trace([0, 1])
        probabilities: cb.Array[array_type] = cb.Array(2)

        @cb.process
        def classify(self):
            self.source.predict_proba(self.probabilities, 1.0)

    with pytest.raises(ModelCompileError, match=r"predict_proba.*Input\[float\].*Array\[float\]"):
        cb.Experiment(Risk()).run()


def test_feature_arguments_require_a_predictor_even_for_empty_arrays():
    class Reader(cb.Model):
        source: cb.Input[float] = cb.inputs.trace([1.0, 2.0])
        row: cb.Array[float] = cb.Array(2)
        empty: cb.Array[int] = cb.Array(0)

        @cb.process
        def read(self):
            self.source.fill(self.row, self.empty)

    model = Reader()
    result = cb.Experiment(model).run(workers=1)
    assert "source: features require inputs.sklearn or inputs.onnx" in result.failure_reasons[0, 0]
    assert result[model].source.consumed[0, 0] == 0


def test_fill_rejects_released_destination_before_reading_input():
    class Target(cb.Model):
        row: cb.Array[float] = cb.Array(2)

    class Reader(cb.Model):
        source: cb.Input[float] = cb.inputs.trace([1.0, 2.0])

        @cb.process
        def read(self):
            child = cb.spawn(Target)
            row = child.row
            cb.release(child)
            self.source.fill(row)

    model = Reader()
    result = cb.Experiment(model).run(workers=1)
    assert "cannot fill an array" in result.failure_reasons[0, 0]
    assert result[model].source.consumed[0, 0] == 0


def test_unbound_prediction_on_a_spawned_child_reports_its_own_field():
    class Child(cb.Model):
        optional: cb.Input[float] | None

        @cb.process
        def read(self):
            self.optional.next(1)

    class Parent(cb.Model):
        @cb.process
        def create(self):
            cb.spawn(Child)

    result = cb.Experiment(Parent()).run(workers=1)
    assert "Child.optional: optional input is unbound" in result.failure_reasons[0, 0]
