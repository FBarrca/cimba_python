"""Write completed trials directly to their final, object-addressed results."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType

import numpy as np

from cimba.engine.abi import TrialStatus
from cimba.engine.runtime import Captured, prediction_bytes
from cimba.inputs.predictions import InputRequest, PredictionTrace, decode, read_outputs
from cimba.inputs.sources import InputError, TraceSource
from cimba.results import InputRecord, InstanceResults, Samples, Signal, TrialFailure
from cimba.schema import INPUT_KINDS, Assembly

from .bindings import InputBinding, TrialBlocks
from .descriptors import Descriptors
from .design import Design, Key
from .inputs import InputSpec
from .plan import Columns, TrialPlan
from .settings import TrialsFailed


@dataclass(frozen=True, eq=False)
class _Recording:
    """Actual rows by replication for one point, independent of the provider."""

    rows: dict[int, np.ndarray]

    def prefix(self, replication: int, count: int) -> np.ndarray:
        values = self.rows[replication]
        # Only a wrapping source can have more successful reads than positions.
        return np.resize(values, count) if count > len(values) else values[:count]


@dataclass(frozen=True, eq=False)
class _PredictionRecording:
    """Each replication's native log, never the graph or its sessions."""

    logs: list[bytes] | None

    def log(self, replication: int) -> bytes:
        if self.logs is None:
            raise InputError("replaying predictions requires record=True")
        return self.logs[replication]


@dataclass(frozen=True, eq=False)
class Replay:
    """No snapshot, trial blocks or generated row cache survive through this callable."""

    choices: tuple[InputSpec | _Recording | _PredictionRecording | None, ...]
    label: str
    seeds: np.ndarray
    consumed: np.ndarray
    structural: bool
    lengths: dict[tuple[int, int], int]

    def _choice(self, point: int, replication: int):
        if self.structural and not -len(self.choices) <= point < len(self.choices):
            raise KeyError(f"{self.label} is not part of design point {point}")
        spec = self.choices[point]
        if spec is None:
            raise KeyError(f"{self.label} is not part of design point {point}")
        # Sparse recordings use nonnegative keys. Keep NumPy indexing semantics.
        return spec, range(len(self.choices))[point], range(self.seeds.shape[1])[replication]

    def requests(self, point: int, replication: int) -> tuple[InputRequest, ...]:
        spec, _, replication = self._choice(point, replication)
        if not isinstance(spec, _PredictionRecording):
            raise InputError("requests are only available for predicted inputs")
        return decode(spec.log(replication))

    def realization(self, point: int, replication: int) -> TraceSource:
        spec, _, rep = self._choice(point, replication)
        if isinstance(spec, _PredictionRecording):
            return PredictionTrace.from_log(spec.log(rep))
        values = self(point, replication, prefix=True).copy()
        return TraceSource(values, sha256(values.data).hexdigest(), partial=True)

    def __call__(self, point: int, replication: int, *, prefix: bool = False) -> np.ndarray:
        spec, point, replication = self._choice(point, replication)
        if isinstance(spec, _PredictionRecording):
            values, _ = read_outputs(spec.log(replication))
            return values
        seed = int(self.seeds[point, replication])
        count = int(self.consumed[point, replication])
        if isinstance(spec, _Recording):
            return spec.prefix(replication, count)
        return spec.replay(seed, count, length=self.lengths.get((point, replication)),
                           prefix=prefix)


class _Input:
    def __init__(self, shape: tuple[int, int]):
        self.choices: list[InputSpec | None] = [None] * shape[0]
        self.consumed = np.zeros(shape, dtype=np.uint64)
        self.extended = np.zeros(shape, dtype=np.int64)
        self.lengths: dict[tuple[int, int], int] = {}
        self.recorded: dict[int, _Recording | _PredictionRecording] = {}

    def write(self, binding: InputBinding, trials: TrialBlocks,
              positions: slice | np.ndarray, reps: slice) -> None:
        shape = trials.columns.points, trials.reps
        self.consumed[positions, reps] = binding.slots["cursor"].reshape(shape)
        if binding.extended is not None:
            self.extended[positions, reps] = binding.extended.reshape(shape)
            # Only retries need an override for the original request length.
            for index in np.flatnonzero(binding.extended):
                i, j = divmod(int(index), trials.reps)
                if not binding.column.at(i).record:
                    point = i if isinstance(positions, slice) else int(positions[i])
                    self.lengths[point, reps.start + j] = int(binding.slots["length"][index])

        if not any(spec.predicted or spec.record for spec in binding.column.specs):
            return
        points = range(shape[0]) if isinstance(positions, slice) else positions
        for i, point in enumerate(points):
            spec = binding.column.at(i)
            if spec.predicted:
                # Drop the predictor from results even when recording is off.
                saved = self.recorded.setdefault(
                    int(point), _PredictionRecording([] if spec.record else None))
                assert isinstance(saved, _PredictionRecording)
                if saved.logs is None:
                    continue
                assert binding.logs is not None
                start = i * trials.reps
                logs = binding.logs[start:start + trials.reps]
                if isinstance(spec.source, PredictionTrace):
                    saved.logs[reps] = [spec.source.log[:int(n)] for n in logs["read"]]
                else:
                    saved.logs[reps] = prediction_bytes(logs)
                continue
            if not spec.record:
                continue
            assert spec.request is not None
            recording = self.recorded.setdefault(int(point), _Recording({}))
            assert isinstance(recording, _Recording)
            for j, rep in enumerate(range(reps.start, reps.stop)):
                index = i * trials.reps + j
                row = binding.current(index, spec.request, int(trials.seeds[index]))
                recording.rows[rep] = (row.values[spec.member] if row.values.ndim == 2
                                       else row.values)

    def finish(self, label: str, seeds: np.ndarray, structural: bool) -> InputRecord:
        choices = (tuple(self.recorded.get(i, spec) for i, spec in enumerate(self.choices))
                   if self.recorded else tuple(self.choices))
        replay = Replay(choices, label, seeds, self.consumed, structural, self.lengths)
        # Sweeping a different field can repeat one binding at every point.
        # Describe it once, especially when it carries external model metadata.
        descriptions = {spec: spec.describe() if spec is not None else None
                        for spec in dict.fromkeys(self.choices)}
        source = tuple(descriptions[spec] for spec in self.choices)
        return InputRecord(source, self.consumed, self.extended, replay)


def _signal(samples) -> Signal:
    return Signal(tuple(tuple(pair if pair is not None else (np.empty(0), np.empty(0))
                              for pair in point) for point in samples))


class Collector:
    """One destination per logical trial, including repeated focused selections."""

    def __init__(self, assembly: Assembly, design: Design, seeds: np.ndarray,
                 structural: bool, captures: bool):
        self.assembly = assembly
        self.design = design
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
                elif field.kind in INPUT_KINDS:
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
            # Native buffers can end in the middle of a UTF-8 character.
            messages = trials.headers["failure"]["error"].reshape(shape)
            reasons = np.char.decode(messages, "utf-8", errors="replace")
            if on_failure == "raise":
                # Translate from this structural group and memory chunk to the
                # result matrix before looking up the original experiment trial.
                i, j = divmod(int(failed.argmax()), trials.reps)
                p = (range(len(self.seeds))[positions][i] if isinstance(positions, slice)
                     else int(positions[i]))
                r = reps.start + j
                failure = TrialFailure(*self.design.coordinate(p, r),
                                       int(self.seeds[p, r]), str(reasons[i, j]))
                count = int(failed.sum())
                noun = "trial" if count == 1 else "trials"
                raise TrialsFailed(f"{count} {noun} failed: {failure.reason}", failure=failure)
            if self._reasons is None:
                self._reasons = np.full(self.seeds.shape, "", dtype=object)
            self._reasons[dest] = reasons
        for key in plan.outputs:
            self._samples[key][dest] = trials.field(key).reshape(shape)
        for binding in trials.inputs:
            self._inputs[binding.column.key].write(binding, trials, positions, reps)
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
                elif field.kind in INPUT_KINDS:
                    fields[field.name] = self._inputs[key].finish(
                        instance.label, self.seeds, self.structural)
                elif field.kind == "entity" and self.captures:
                    # An unselected option still exposes its empty signals.
                    if key in self._signals or (instance.model not in self._present
                                                and instance.values[field.name].captured):
                        fields[field.name] = _signal(self._signal_cells(key))
            outcomes[instance.model] = InstanceResults(instance.label, fields)
        if self._reasons is None:
            reasons = np.full(self.seeds.shape, "", dtype="<U1")
        else:
            reasons = self._reasons.astype(str)
        return MappingProxyType(outcomes), reasons
