"""Bindings shared by model callbacks and user-defined nopython helpers."""

from cimba import random
from cimba.engine import random_symbols
from cimba.random import compiled
from .calls import scalar_call
from .numba_compat import overload


# Most public random functions call one scalar engine operation. The Student
# t distribution takes (v, m, s) in Python and (m, s, v) in the engine.
for name in compiled.__all__:
    if name not in {"student_t", "categorical", "hypoexponential", "hyperexponential"}:
        scalar_call(getattr(random, name), getattr(compiled, name))
scalar_call(random.student_t, random_symbols.random_t, order=(1, 2, 0))


@overload(random.hypoexponential)
def hypoexponential(means):
    def draw(means):
        return compiled.hypoexponential(means)
    return draw


@overload(random.hyperexponential)
def hyperexponential(means, probabilities):
    def draw(means, probabilities):
        return compiled.hyperexponential(means, probabilities)
    return draw


@overload(random.categorical)
def categorical(probabilities):
    def draw(probabilities):
        return compiled.categorical(probabilities)
    return draw
