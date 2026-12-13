"""Immutable, object-addressed outcomes detached from native trial blocks."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from cimba.inputs.predictions import InputRequest
from cimba.inputs.sources import TraceSource
from .samples import (
    PairedComparison as PairedComparison, SampleSummary as SampleSummary, Samples as Samples,
)


def _frozen_provenance(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _frozen_provenance(item)
                                 for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_frozen_provenance(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_frozen_provenance(item) for item in value)
    if isinstance(value, np.ndarray):
        frozen = value.copy()
        frozen.flags.writeable = False
        return frozen
    return value


@dataclass(frozen=True)
class InputRecord:
    source: tuple[Mapping[str, Any] | None, ...]
    consumed: np.ndarray
    extended: np.ndarray
    rows_by_trial: Any

    def __post_init__(self):
        # A description shared by multiple points needs only one frozen copy.
        frozen = {}
        sources = []
        for description in self.source:
            key = id(description)
            if key not in frozen:
                frozen[key] = _frozen_provenance(description)
            sources.append(frozen[key])
        object.__setattr__(self, "source", tuple(sources))
        self.consumed.flags.writeable = False
        self.extended.flags.writeable = False

    def rows(self, point: int, replication: int) -> np.ndarray:
        """Legacy replay. For traces this returns the whole reference array."""
        values = np.asarray(self.rows_by_trial(point, replication)).copy()
        values.flags.writeable = False
        return values

    def prefix(self, point: int, replication: int) -> np.ndarray:
        """Raw values through the furthest position read, including wraps."""
        values = np.asarray(self.rows_by_trial(point, replication, prefix=True)).copy()
        values.flags.writeable = False
        return values

    def requests(self, point: int, replication: int) -> tuple[InputRequest, ...]:
        """Recorded predictions, including any made by spawned copies."""
        return self.rows_by_trial.requests(point, replication)

    def realization(self, point: int, replication: int) -> TraceSource:
        """Freeze this prefix, preserving prediction boundaries for replay."""
        return self.rows_by_trial.realization(point, replication)


@dataclass(frozen=True)
class Signal:
    """Captured series addressed by design point and replication."""

    trials: tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...]

    def __post_init__(self):
        for point in self.trials:
            for time, value in point:
                time.flags.writeable = False
                value.flags.writeable = False

    def trial(self, point: int, replication: int):
        """Return read-only ``(times, values)`` arrays for one trial."""
        return self.trials[point][replication]

    @classmethod
    def join(cls, chunks: tuple["Signal", ...]) -> "Signal":
        return cls(tuple(
            tuple(sample for chunk in chunks for sample in chunk.trials[point])
            for point in range(len(chunks[0].trials))))


class InstanceResults:
    def __init__(self, label: str, fields: dict[str, Any]):
        self._label = label
        self._fields = MappingProxyType(fields)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._fields[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class RunMeta(Mapping):
    def __init__(self, values: Mapping):
        self._values = MappingProxyType({
            name: RunMeta(value) if isinstance(value, Mapping) else _frozen_provenance(value)
            for name, value in values.items()})

    def __getitem__(self, name) -> Any:
        return self._values[name]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __getattr__(self, name) -> Any:
        try:
            return self._values[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


@dataclass(frozen=True)
class TrialFailure:
    """A failed trial identified by its coordinates in the original experiment."""

    point: int
    replication: int
    seed: int
    reason: str


@dataclass(frozen=True)
class Results:
    by_object: MappingProxyType
    failed: np.ndarray
    failure_reasons: np.ndarray
    seeds: np.ndarray
    meta: RunMeta
    design: Any

    def __post_init__(self):
        if not isinstance(self.meta, RunMeta):
            object.__setattr__(self, "meta", RunMeta(self.meta))
        for array in (self.failed, self.failure_reasons, self.seeds):
            array.flags.writeable = False

    def __getitem__(self, model):
        return self.by_object[model]

    def levels(self, sweep):
        return self.design.levels(sweep)

    def failures(self) -> list[TrialFailure]:
        """List failures in result order, ready to pass to Experiment.only()."""
        failures = []
        for p, r in zip(*np.nonzero(self.failed)):
            point, replication = self.design.coordinate(int(p), int(r))
            failures.append(TrialFailure(point, replication, int(self.seeds[p, r]),
                                         str(self.failure_reasons[p, r])))
        return failures

    def to_table(self):
        """One row per trial with original coordinates and full output paths."""
        outputs = [(f"{instance._label}.{name}", value)
                   for instance in self.by_object.values()
                   for name, value in instance._fields.items() if isinstance(value, Samples)]
        rows = []
        points, replications = self.failed.shape
        for p in range(points):
            for r in range(replications):
                point, replication = self.design.coordinate(p, r)
                row = {"point": point, "replication": replication,
                       "seed": int(self.seeds[p, r]),
                       "failed": bool(self.failed[p, r]),
                       "reason": str(self.failure_reasons[p, r])}
                for name, values in outputs:
                    row[name] = values[p, r]
                rows.append(row)
        return rows
