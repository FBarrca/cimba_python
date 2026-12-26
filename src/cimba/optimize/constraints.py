"""Bounds on sample means of per-trial simulation outputs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass
from enum import Enum
from math import isfinite
from numbers import Real


class OptimizationStatus(Enum):
    FEASIBLE = "feasible"
    NO_FEASIBLE_SOLUTION = "no_feasible_solution"
    VALIDATION_FAILED = "validation_failed"


@dataclass(frozen=True)
class Constraint:
    measure: Callable
    _: KW_ONLY
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self):
        if not callable(self.measure):
            raise TypeError("constraint measure must be callable")
        if self.lower is None and self.upper is None:
            raise ValueError("a constraint needs a lower or upper bound")
        for bound in (self.lower, self.upper):
            if bound is not None and (not isinstance(bound, Real) or not isfinite(bound)):
                raise ValueError("constraint bounds must be finite real numbers")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("lower bound exceeds upper bound")
