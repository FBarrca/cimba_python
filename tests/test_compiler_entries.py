"""Batch code generation, virtual dispatch, specialization and code ownership."""

from concurrent.futures import ThreadPoolExecutor
import gc
import sys
from threading import Barrier
import weakref

from llvmlite.binding import Linkage
from numba import TypingError, from_dtype, njit
import numpy as np
import pytest

import cimba as cb
from cimba.compiler import Compilation, ModelCompileError, ensure
from cimba.compiler.numba_compat import ClassLibrary
from cimba.schema import ClassSchema


def compiled(cls):
    return ensure(ClassSchema.of(cls))


@pytest.mark.parametrize("operation", [
    pytest.param(lambda self: self.capacity(), id="resource"),
    pytest.param(lambda self: self.level(), id="level"),
    pytest.param(lambda self: self.get(), id="queue"),
    pytest.param(lambda self: self.sample_count(), id="dataset"),
    pytest.param(lambda self: cb.acquire_any((self,)), id="acquire_any"),
])
def test_model_fields_cannot_turn_a_model_into_a_native_handle(operation):
    read = njit(operation)

    class Ordinary(cb.Model):
        resource_handle: int = 0
        fractional_handle: int = 0
        dataset_handle: int = 0

        @cb.process
        def run(self):
            read(self)

    # A mistaken match here could treat arbitrary model data as a pointer.
    # Reject it at compile time, before any native callback is executed.
    with pytest.raises(ModelCompileError):
        compiled(Ordinary)


def test_model_fields_cannot_turn_a_model_into_an_input_slot():
    class Ordinary(cb.Model):
        kind: int = 0
        stream_state: int = 0
        cursor: int = 0
        step: int = 0
        length: int = 0

        @cb.process
        def run(self):
            self.remaining()

    with pytest.raises(ModelCompileError, match="remaining"):
        compiled(Ordinary)


def test_native_methods_do_not_claim_unrelated_numpy_records():
    record = from_dtype(np.dtype([("resource_handle", np.uintp)], align=True))

    @njit
    def capacity(value):
        return value.capacity()

    # Numba may report the missing record member directly as a KeyError.
    with pytest.raises((KeyError, TypingError), match="capacity"):
        capacity.compile((record,))


def test_model_methods_can_use_the_same_names_as_entity_operations():
    class Named(cb.Model):
        resource_handle: int = 12
        container_handle: int = 3
        total: cb.Output[int]

        @cb.function
        def capacity(self) -> int:
            return self.resource_handle

        @cb.function
        def level(self) -> int:
            return self.container_handle

        @cb.process
        def measure(self):
            self.total = self.capacity() + self.level()

    model = Named()
    result = cb.Experiment(model).run(workers=1, on_failure="raise")
    assert result[model].total[0, 0] == 15


def siblings(base, *classes):
    class Family(cb.Model):
        children: list[base]

    group = Family()
    group.children = [cls() for cls in classes]
    return group


def test_focused_run_shares_inherited_code_between_selected_alternatives():
    class Rule(cb.Model):
        threshold: cb.Param[int] = 0
        total: cb.Output[int]

        @cb.process
        def apply(self):
            self.total = self.threshold

    class Root(cb.Model):
        rule: Rule

    choices = [type(name, (Rule,), {})() for name in ("Low", "Medium", "High")]
    for i, choice in enumerate(choices):
        choice.threshold = i + 1
    root = Root()
    root.rule = cb.sweep(choices)
    experiment = cb.Experiment(root)
    focused = experiment.only(trials=[0, 1], workers=1)
    assert focused.meta.compile.misses == 3  # Root and the first two rules.
    first, second = (compiled(type(rule)) for rule in choices[:2])
    assert first.entries["apply"] == second.entries["apply"]
    result = experiment.run(workers=1, on_failure="raise")
    assert result.meta.compile.misses == 1
    assert [result[rule].total[i, 0] for i, rule in enumerate(choices)] == [1, 2, 3]
    assert experiment.run(workers=1).meta.compile.misses == 0


def test_concurrent_compilers_publish_once_and_count_misses_locally():
    class Counter(cb.Model):
        count: cb.Output[int]

        @cb.process
        def tick(self):
            self.count += 1

    schema = ClassSchema.of(Counter)
    barrier = Barrier(4)

    def prepare(_):
        compilation = Compilation()
        with compilation.active():
            barrier.wait(timeout=10)
            return ensure(schema), compilation.misses

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(prepare, range(4)))
    assert len({id(cls) for cls, _ in results}) == 1
    assert sum(misses for _, misses in results) == 1


def test_inherited_entries_read_the_runtime_table_and_keep_the_library_alive():
    class Policy(cb.Model):
        result: cb.Output[float] = 0.0

        @cb.function
        def rate(self, scale: float = 1.0) -> float:
            return scale

        @cb.process
        def apply(self):
            self.result = self.rate()

        @cb.on_end
        def finish(self):
            self.result *= 2.0

    class First(Policy):
        @cb.function
        def rate(self, scale: float = 1.0) -> float:
            return 3.0 * scale

    class Second(Policy):
        extra: float = 8.0

        @cb.function
        def rate(self, scale: float = 1.0) -> float:
            return self.extra * scale

    class DifferentDefault(Second):
        @cb.function
        def rate(self, scale: float = 0.5) -> float:
            return self.extra * scale

    group = siblings(Policy, First, Second, DifferentDefault)
    result = cb.Experiment(group).run(workers=1, on_failure="raise")
    assert [result[m].result[0, 0] for m in group.children] == [6.0, 16.0, 8.0]
    assert not compiled(type(group)).libraries  # A data-only class needs no LLVM module.
    first, second, third = map(compiled, (First, Second, DifferentDefault))
    assert len(first.libraries) == 1
    assert first.entries["apply"] == second.entries["apply"] != third.entries["apply"]
    assert first.entries["finish"] == second.entries["finish"] == third.entries["finish"]
    assert first.entries["rate"] != second.entries["rate"]

    model = Second()
    experiment = cb.Experiment(model)
    experiment.run(workers=1, on_failure="raise")
    owner = weakref.ref(first.libraries[0])
    original_class = weakref.ref(first)
    del first, second, third, group, result
    cb.clear_cache()
    gc.collect()
    assert original_class() is None
    assert owner() is not None
    assert experiment.run(workers=1, on_failure="raise")[model].result[0, 0] == 16.0


def test_array_errors_keep_the_concrete_class_name():
    class Reader(cb.Model):
        data: cb.Array[int] = cb.Array([12])
        index: cb.Param[int] = 0
        result: cb.Output[int]

        @cb.process
        def read(self):
            self.result = self.data[self.index]

    class A(Reader):
        pass

    class B(Reader):
        pass

    group = siblings(Reader, A, B)
    group.children[1].index = 1
    result = cb.Experiment(group).run(workers=1)
    assert result.failure_reasons[0, 0] == "B.data[1]: index out of range for length 1"
    assert compiled(A).entries["read"] != compiled(B).entries["read"]


def test_receiver_escaping_to_a_helper_or_reading_distinct_fields_is_specialized():
    @njit
    def value(model):
        return model.extra

    class Base(cb.Model):
        direct: cb.Output[float]
        helper: cb.Output[float]

        @cb.on_start
        def start(self):
            self.direct = self.extra

        @cb.process
        def run(self):
            self.helper = value(self)

    class Integers(Base):
        extra: int = 4

    class Floats(Base):
        extra: float = 2.5

    class MoreFloats(Base):
        extra: float = 3.5

    group = siblings(Base, Integers, Floats, MoreFloats)
    results = cb.Experiment(group).run(workers=1, on_failure="raise")
    for model in group.children:
        assert results[model].direct[0, 0] == results[model].helper[0, 0] == model.extra
    integer, left, right = map(compiled, (Integers, Floats, MoreFloats))
    assert integer.entries["start"] != left.entries["start"] == right.entries["start"]
    assert left.entries["run"] != right.entries["run"]
    assert len(value.signatures) == 3


def test_method_errors_are_local_and_never_publish_a_partial_class():
    class Broken(cb.Model):
        answer: cb.Output[int]

        @cb.on_start
        def start(self):
            self.answer = 13

        @cb.on_end
        def finish(self):
            self.answer += self.missing

    before = cb.cache_info().currsize
    for _ in range(2):
        with pytest.raises(ModelCompileError, match=r"test_compiler_entries.py:\d+: Broken.finish"):
            cb.Experiment(Broken()).run(workers=1)
        assert cb.cache_info().currsize == before


def test_batched_code_preserves_environment_and_exception_reporting(monkeypatch):
    table = np.array([3, 5, 7], dtype=np.int64)

    class Calculation(cb.Model):
        value: cb.Output[int] = 0
        denominator: cb.Param[int] = 0

        @cb.on_start
        def start(self):
            self.value = np.sum(table.copy())

        @cb.on_end
        def finish(self):
            self.value = self.value // self.denominator

    reported = []
    monkeypatch.setattr(sys, "unraisablehook", lambda info: reported.append(info.exc_type))
    model = Calculation()
    experiment = cb.Experiment(model)
    for _ in range(2):
        result = experiment.run(workers=1, on_failure="raise")
        assert result[model].value[0, 0] == 15
        cb.clear_cache()
        gc.collect()
    assert reported == [ZeroDivisionError, ZeroDivisionError]


@pytest.fixture
def lowerings(monkeypatch):
    """Count work done, independent of host speed or load."""
    seen = []
    lower = ClassLibrary.lower

    def observe(library, context, method, sig, *, body=None):
        seen.append((method.__name__, body is not None))
        return lower(library, context, method, sig, body=body)

    monkeypatch.setattr(ClassLibrary, "lower", observe)
    return seen


def _channel(index, delay):
    @cb.process
    def tick(self):
        cb.hold(duration=delay)
        self.samples[index] += cb.now()
        self.samples[index] *= 2.0
    return tick


class Channels(cb.Model):
    samples: cb.Array[float] = cb.Array(32)
    weighted: cb.Output[float] = 0.0

    @cb.on_end
    def report(self):
        for i in range(len(self.samples)):
            self.weighted += (i + 1) * self.samples[i]


def test_only_native_entries_require_external_definitions():
    code = compiled(Channels)
    library, = code.libraries
    # A separate exported Numba function would keep a second copy of an
    # inlined loop. The optimizer is free to retain a shared implementation.
    exported = {library.get_pointer_to_function(fn.name)
                for fn in library.get_defined_functions() if fn.linkage == Linkage.external}
    assert exported == set(code.entries.values())


def test_generated_methods_use_one_body_and_supply_their_own_arguments(lowerings):
    methods = {f"tick_{i}": _channel(i, (32 - i) / 4) for i in range(32)}
    model = type("Network", (Channels,), methods)()
    experiment = cb.Experiment(model, replications=4)
    expected = sum((i + 1) * (32 - i) / 2 for i in range(32))
    for workers in (1, 3):
        result = experiment.run(workers=workers, on_failure="raise")
        np.testing.assert_array_equal(result[model].weighted, [[expected] * 4])
        cb.clear_cache()
        gc.collect()
    assert lowerings == [("tick", True), ("report", False)]


def test_generated_methods_keep_bounds_checks_per_entry(lowerings):
    model = type("InvalidChannel", (Channels,), {
        "first": _channel(2, 1.0), "out_of_range": _channel(37, 2.0)})()
    result = cb.Experiment(model).run(workers=1)
    assert result.failure_reasons[0, 0] == (
        "InvalidChannel.samples[37]: index out of range for length 32")
    assert lowerings.count(("tick", True)) == 1


def test_generated_methods_specialize_control_flow_and_literal_arguments(lowerings):
    # A tuple with heterogeneous members can only be indexed at compile time.
    def factory(index):
        @cb.process
        def branch(self):
            values = (2.5, 3)
            if index:
                self.samples[index] = values[index] * 2
            else:
                self.samples[index] = values[index]
        return branch

    model = type("Branches", (Channels,), {"a": factory(0), "b": factory(1)})()
    result = cb.Experiment(model).run(workers=1, on_failure="raise")
    assert result[model].weighted[0, 0] == 14.5
    assert lowerings.count(("branch", False)) == 2


def test_generated_methods_keep_scalar_types_and_wide_integers_distinct(lowerings):
    model = type("Mixed", (Channels,), {
        "integer": _channel(0, 1), "real": _channel(1, 1.5),
        "unsigned": _channel(1 << 63, 2.0)})()
    result = cb.Experiment(model).run(workers=1)
    assert result.failed[0, 0]
    assert lowerings.count(("tick", True)) == 2
    assert lowerings.count(("tick", False)) == 1
