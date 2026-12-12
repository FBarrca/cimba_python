"""Write completed trials directly to their final, object-addressed results."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from cimba.engine.abi import TrialStatus
from cimba.engine.runtime import Captured
from cimba.results import InputRecord, InstanceResults, Samples, Signal
from cimba.schema import Assembly

from .bindings import TrialBlocks
from .descriptors import Descriptors
from .design import Key
from .inputs import InputSpec
from .plan import Columns, TrialPlan
from .settings import TrialsFailed


@dataclass(frozen=True, eq=False)
class Replay:
    """No snapshot, trial blocks or generated row cache survive through this callable."""

    choices: tuple[InputSpec | None, ...]
    label: str
    seeds: np.ndarray
    consumed: np.ndarray
    structural: bool

    def __call__(self, point: int, replication: int) -> np.ndarray:
        if self.structural and not 0 <= point < len(self.choices):
            raise KeyError(f"{self.label} is not part of design point {point}")
        spec = self.choices[point]
        if spec is None:
            raise KeyError(f"{self.label} is not part of design point {point}")
        return spec.replay(int(self.seeds[point, replication]),
                           int(self.consumed[point, replication]))


class _Input:
    def __init__(self, shape: tuple[int, int]):
        self.choices: list[InputSpec | None] = [None] * shape[0]
        self.consumed = np.zeros(shape, dtype=np.uint64)
        self.extended = np.zeros(shape, dtype=np.int64)

    def finish(self, label: str, seeds: np.ndarray, structural: bool) -> InputRecord:
        replay = Replay(tuple(self.choices), label, seeds, self.consumed, structural)
        source: tuple[Any, ...] = tuple(spec.source.describe() if spec is not None else None
                                        for spec in self.choices)
        return InputRecord(source, self.consumed, self.extended, replay)


def _signal(samples) -> Signal:
    return Signal(tuple(tuple(pair if pair is not None else (np.empty(0), np.empty(0))
                              for pair in point) for point in samples))


class Collector:
    """One destination per logical trial, including repeated focused selections."""

    def __init__(self, assembly: Assembly, seeds: np.ndarray,
                 structural: bool, captures: bool):
        self.assembly = assembly
        self.seeds = seeds
        self.structural = structural
        self.captures = captures
        self.failed = np.zeros(seeds.shape, dtype=bool)
        self._reasons: np.ndarray | None = None
        self._present = set()
        self._samples: dict[Key, np.ndarray] = {}
        self._inputs: dict[Key, _Input] = {}
        self._signals: dict[Key, list] = {}
        for instance in assembly.instances:
            for field in instance.schema.fields:
                key = instance.model, field.name
                if field.kind == "output":
                    self._samples[key] = np.full(seeds.shape, np.nan)
                elif field.kind in {"input", "series"}:
                    self._inputs[key] = _Input(seeds.shape)

    def _signal_cells(self, key: Key) -> list:
        if key not in self._signals:
            points, reps = self.seeds.shape
            self._signals[key] = [[None] * reps for _ in range(points)]
        return self._signals[key]

    def register(self, plan: TrialPlan, columns: Columns, tables: Descriptors,
                 positions: slice | np.ndarray) -> None:
        self._present.update(plan.layout.by_object)
        for _, key in tables.captures:
            self._signal_cells(key)
        for column in columns.inputs:
            choices = self._inputs[column.key].choices
            if isinstance(positions, slice):
                choices[positions] = (column.specs * columns.points
                                      if len(column.specs) == 1 else column.specs)
            else:
                for i, position in enumerate(positions):
                    choices[position] = column.at(i)

    def write(self, plan: TrialPlan, trials: TrialBlocks, captured: Captured | None,
              positions: slice | np.ndarray, reps: slice, on_failure: str) -> None:
        shape = trials.columns.points, trials.reps
        failed = trials.headers["status"].reshape(shape) != TrialStatus.OK
        dest = positions, reps
        self.failed[dest] = failed
        if failed.any():
            reasons = trials.headers["error"].reshape(shape).astype(str)
            if on_failure == "raise":
                raise TrialsFailed(f"{int(failed.sum())} trials failed: {reasons[failed][0]}")
            if self._reasons is None:
                self._reasons = np.full(self.seeds.shape, "",
                                        dtype=object if self.structural else reasons.dtype)
            self._reasons[dest] = reasons
        for key in plan.outputs:
            self._samples[key][dest] = trials.field(key).reshape(shape)
        for binding in trials.inputs:
            record = self._inputs[binding.column.key]
            record.consumed[dest] = binding.slots["cursor"].reshape(shape)
            if binding.extended is not None:
                record.extended[dest] = binding.extended.reshape(shape)
        if captured is not None:
            rows = range(shape[0]) if isinstance(positions, slice) else positions
            for index, key in trials.tables.captures:
                cells = self._signals[key]
                for i, row in enumerate(rows):
                    start = i * trials.reps
                    cells[row][reps] = captured[index][start:start + trials.reps]

    def finish(self) -> tuple[MappingProxyType, np.ndarray]:
        outcomes = {}
        for instance in self.assembly.instances:
            fields = {}
            for field in instance.schema.fields:
                key = instance.model, field.name
                if field.kind == "output":
                    samples = self._samples[key]
                    samples[self.failed] = np.nan
                    fields[field.name] = Samples(samples)
                elif field.kind in {"input", "series"}:
                    fields[field.name] = self._inputs[key].finish(
                        instance.label, self.seeds, self.structural)
                elif field.kind == "entity" and self.captures:
                    # An unselected option still exposes its empty signals.
                    if key in self._signals or (instance.model not in self._present
                                                and instance.values[field.name].captured):
                        fields[field.name] = _signal(self._signal_cells(key))
            outcomes[instance.model] = InstanceResults(fields)
        if self._reasons is None:
            reasons = np.full(self.seeds.shape, "", dtype="<U1")
        elif self.structural:
            reasons = self._reasons.astype(str)
        else:
            reasons = self._reasons
        return MappingProxyType(outcomes), reasons
