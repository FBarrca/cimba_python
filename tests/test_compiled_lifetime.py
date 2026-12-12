"""Compiled address owners must outlive every parent that embeds them."""

import gc
import weakref

import numpy as np
from numba import njit

import cimba as cb
from cimba.compiler import ensure
from cimba.schema import ClassSchema


class Tree(cb.Model):
    output: cb.Output[int] = 0

    @cb.process
    def run(self):
        cb.spawn(Branch, root=self)


class Branch(cb.Model):
    root: cb.Ref[Tree]

    @cb.process
    def run(self):
        cb.spawn(Leaf, root=self.root)


class Leaf(cb.Model):
    root: cb.Ref[Tree]
    data: cb.Array[int] = cb.Array([10, 20, 30])

    @cb.on_start
    def begin(self):
        self.data[0] += 1
        self.root.output += self.data[0]

    @cb.process
    def run(self):
        self.root.output += self.value()

    @cb.function
    def value(self) -> int:
        return self.data[1]

    @cb.on_end
    def finish(self):
        self.root.output += self.data[2]


def test_prepared_snapshots_pin_transitive_dependencies_across_cache_clears():
    cb.clear_cache()
    model = Tree()
    first = cb.Experiment(model, replications=4)
    for workers in (1, 3):
        np.testing.assert_array_equal(first.run(workers=workers)[model].output, [[61] * 4])
    code = [weakref.ref(ensure(ClassSchema.of(cls))) for cls in (Tree, Branch, Leaf)]
    cb.clear_cache()
    gc.collect()
    assert cb.cache_info().currsize == 0
    assert all(ref() is not None for ref in code)
    second = cb.Experiment(model)
    for _ in range(3):
        assert second.run(workers=1)[model].output[0, 0] == 61
        cb.clear_cache()
        gc.collect()
        np.testing.assert_array_equal(first.run(workers=4)[model].output, [[61] * 4])
    del first
    gc.collect()
    assert all(ref() is None for ref in code)
    assert second.run(workers=1)[model].output[0, 0] == 61


@njit
def start_branch(root):
    cb.spawn(Branch, root=root)


class UsesHelper(Tree):
    @cb.process
    def run(self):
        start_branch(self)


def test_njit_helpers_that_embed_spawn_tables_keep_them_and_disable_disk_caching():
    cb.clear_cache()
    model = UsesHelper()
    assert cb.Experiment(model).run(workers=1)[model].output[0, 0] == 61
    assert all(result.library.has_dynamic_globals for result in start_branch.overloads.values())
    branch = weakref.ref(ensure(ClassSchema.of(Branch)))
    cb.clear_cache()
    gc.collect()
    assert branch() is not None
    assert cb.Experiment(model).run(workers=1)[model].output[0, 0] == 61


def test_logging_literals_belong_to_the_compiled_module():
    class Log(cb.Model):
        @cb.process
        def emit(self):
            cb.log(0, "started")
            cb.log(0, "measurement", 5)

    experiment = cb.Experiment(Log())
    experiment.run(workers=1, on_failure="raise")
    cb.clear_cache()
    gc.collect()
    experiment.run(workers=1, on_failure="raise")
