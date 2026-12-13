"""Lifetimes of reusable trial plans, compiled callbacks and generated rows."""

from __future__ import annotations

from threading import RLock

import numpy as np

from cimba.engine.runtime import run_blocks
from cimba.results import Results
from cimba.schema import Assembly

from .design import Design
from .execution import Group, execute
from .plan import PreparedTree, TrialPlan
from .rows import RowCache
from .settings import ExperimentConfigError, Window


# The native worker limit is process-wide. Serialize its configuration as
# well as execution, including the mutable row cache and prepared tables.
_execution_lock = RLock()


class Snapshot:
    """A configured tree with lazily compiled, reusable native tables."""

    def __init__(self, assembly: Assembly, window: Window):
        self.assembly = assembly
        self.window = window
        self.plan = TrialPlan(assembly, window)
        self.layout = self.plan.layout
        self._prepared: PreparedTree | None = None
        self._rows = RowCache()

    @property
    def _row_bytes(self) -> int:
        return self._rows.nbytes

    def prepare(self) -> PreparedTree:
        if self._prepared is None:
            self._prepared = self.plan.prepare()
        return self._prepared

    def validate(self, design: Design) -> None:
        for slot in self.plan.inputs:
            slot.column(design)

    def group(self, design: Design, positions: slice | np.ndarray) -> Group:
        return Group(self.plan, self.plan.columns(design), self.prepare, positions)

    def execute(self, design: Design, seeds: np.ndarray, groups: tuple[Group, ...], *,
                workers, on_failure, input_memory, captures=True, structural=False) -> Results:
        with _execution_lock:
            return execute(self.assembly, design, seeds, groups, self._rows, run_blocks,
                           workers=workers, on_failure=on_failure, input_memory=input_memory,
                           captures=captures, structural=structural)

    def run(self, design: Design, seeds: np.ndarray, *, workers=None,
            on_failure='record', input_memory=1 << 30, captures=True) -> Results:
        """Run an explicit design, including optimizer candidate batches."""
        if input_memory < 1:
            raise ExperimentConfigError("input_memory must be positive")
        seeds = np.array(seeds, dtype=np.uint64, copy=True)
        if seeds.ndim != 2 or seeds.shape[0] != len(design.points) or not seeds.shape[1]:
            raise ExperimentConfigError("seeds must have shape (points, replications)")
        if not design.points:
            raise ExperimentConfigError("a batch needs at least one point")
        if any(point.index != i for i, point in enumerate(design.points)):
            raise ExperimentConfigError("batch point indices must be consecutive")
        return self.execute(design, seeds, (self.group(design, slice(None)),),
                            workers=workers, on_failure=on_failure,
                            input_memory=input_memory, captures=captures)
