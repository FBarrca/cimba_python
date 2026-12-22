"""Own a chunk's final addresses, pointer tables and mutable trial state."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from cimba.engine.abi import (
    INPUT_EMPTY, INPUT_ONNX, INPUT_REPLAY, INPUT_ROWS, PREDICTION_LOG, TRIAL_HEADER, TrialStatus,
)
from cimba.engine.runtime import release_prediction_logs, seed_inputs
from cimba.inputs.predictions import PredictionSource, PredictionTrace
from cimba.inputs.sources import EmptySource, TraceSource
from cimba.layout import TrialImageLayout

from .descriptors import Descriptors
from .design import Key
from .inputs import InputColumn, InputSpec, RowRequest
from .plan import Columns, PreparedTree
from .rows import Row, Rows
from .settings import ExperimentConfigError

if TYPE_CHECKING:
    from cimba.engine.onnx import Model

T = TypeVar("T")


def _segments(options: tuple[T, ...], reps: int, start: int,
              stop: int) -> Iterator[tuple[slice, T]]:
    """One range for a constant column, otherwise just the overlapping points."""
    if len(options) == 1:
        yield slice(start, stop), options[0]
    else:
        for i in range(start // reps, (stop - 1) // reps + 1):
            yield slice(max(start, i * reps), min(stop, (i + 1) * reps)), options[i]


class InputBinding:
    """A strided input slot and the current row of each generated trial."""

    def __init__(self, column: InputColumn, slots: np.ndarray, rows: Rows):
        self.column = column
        self.slots = slots
        self.extended: np.ndarray | None = None
        self._initial = rows
        self._overrides: dict[int, Row] = {}
        self.logs: np.ndarray | None = None

    def current(self, index: int, request: RowRequest, seed: int) -> Row:
        if index in self._overrides:
            return self._overrides[index]
        return self._initial[request].by_seed[seed]

    def bind(self, seeds: np.ndarray, reps: int, start: int, stop: int,
             predictions: defaultdict[Model | None, list[np.ndarray]]) -> None:
        for region, spec in _segments(self.column.specs, reps, start, stop):
            slots = self.slots[region]
            slots["policy"] = spec.policy
            if spec.distribution is not None:
                spec.distribution.bind(slots)
                seed_inputs(slots, seeds[region] ^ np.uint64(spec.nonce))
            elif spec.request is not None:
                self._bind_rows(region, spec.request, spec.member, seeds, reps)
            elif spec.predicted:
                predictor = spec.source._model if isinstance(spec.source, PredictionSource) else None
                state = slots["prediction"]
                predictions[predictor].append(state["requests"])
                if predictor is None:
                    slots["kind"] = INPUT_REPLAY
                else:
                    slots["kind"] = INPUT_ONNX
                    state["model"] = predictor.address
                if spec.record:
                    self._bind_log(region, spec)
            elif isinstance(spec.source, TraceSource):
                slots["kind"] = INPUT_ROWS
                slots["data"] = spec.source.values.ctypes.data
                slots["length"] = len(spec.source.values)
            elif isinstance(spec.source, EmptySource):
                slots["kind"] = INPUT_EMPTY
            else:
                raise ExperimentConfigError("unsupported input source")

    def _bind_rows(self, region: slice, request: RowRequest, member: int,
                   seeds: np.ndarray, reps: int) -> None:
        slots = self.slots[region]
        slots["kind"] = INPUT_ROWS
        if self.extended is not None:
            # Extended rows can have different lengths and column strides.
            bound = [self.current(i, request, seed)
                     for i, seed in enumerate(seeds[region].tolist(), start=region.start)]
            slots["data"] = [row.address + member * row.values.strides[0] for row in bound]
            slots["length"] = [row.values.shape[-1] for row in bound]
            return

        initial = self._initial[request]
        offset = member * request.length * np.dtype(np.float64).itemsize
        slots["length"] = request.length
        data = slots["data"]
        addresses = initial.addresses
        if addresses is None or region.start % reps or region.stop % reps:
            # Sparse requests and retries covering only part of a point.
            data[:] = [initial.by_seed[seed].address + offset for seed in seeds[region].tolist()]
            return
        if len(addresses) == reps:
            # Broadcast one vector across all points with common seeds.
            data = data.reshape(-1, reps)
        else:
            addresses = addresses[region]
        data[:] = addresses + offset if offset else addresses

    def _bind_log(self, region: slice, spec: InputSpec) -> None:
        if self.logs is None:
            self.logs = np.zeros(len(self.slots), dtype=PREDICTION_LOG)
        logs = self.logs[region]
        # A retry starts at the beginning and can reuse the existing allocation.
        logs["count"] = 0
        if isinstance(spec.source, PredictionTrace):
            logs["data"] = np.frombuffer(spec.source.log, np.uint8).ctypes.data
            logs["bytes"] = len(spec.source.log)
            logs["read"] = 0
        else:
            logs["bytes"] = 0
        self.slots["prediction"]["log"][region] = (
            logs.ctypes.data + np.arange(len(logs), dtype=np.uintp) * logs.itemsize)

    def replace_row(self, index: int, row: Row) -> None:
        if self.extended is None:
            self.extended = np.zeros(len(self.slots), dtype=np.int64)
        self._overrides[index] = row
        self.extended[index] += 1


class TrialBlocks:
    """A single allocation for all trials. Every reset writes at the final address."""

    def __init__(self, layout: TrialImageLayout, prepared: PreparedTree,
                 columns: Columns, seeds: np.ndarray, rows: Rows, tables: Descriptors):
        self.prepared = prepared
        self.tables = tables
        self.columns = columns
        self.reps = seeds.shape[1]
        self.seeds = seeds.ravel()
        count = len(self.seeds)
        self.blocks = np.zeros(count, dtype=f"V{layout.size}")
        self._bytes = self.blocks.view(np.uint8).reshape(count, layout.size)
        self.headers = np.ndarray(count, dtype=TRIAL_HEADER, buffer=self.blocks,
                                  strides=(layout.size,))
        self._records = {
            p.model: np.ndarray(count, dtype=p.record.dtype, buffer=self.blocks,
                                offset=p.offset, strides=(layout.size,))
            for p in layout.placements
        }
        self._indices = np.arange(count, dtype=np.uintp)
        self._addresses = self.blocks.ctypes.data + self._indices * layout.size
        self._members = {}
        for key, offsets in prepared.collections:
            pointers = self._addresses[:, None] + offsets
            # A null reference uses offset zero. All records follow the header.
            pointers[:, offsets == 0] = 0
            self._members[key] = pointers
        self.inputs = tuple(InputBinding(column, self.field(column.key), rows)
                            for column in columns.inputs)
        # Request counters grouped by graph for this attempt. None denotes replay.
        self.predictions: defaultdict[Model | None, list[np.ndarray]] = defaultdict(list)
        self._initialize(0, count)
        self._recorded = tuple((b, b.logs) for b in self.inputs if b.logs is not None)

    def field(self, key: Key) -> np.ndarray:
        model, name = key
        return self._records[model][name]

    def reset(self, start: int, stop: int) -> None:
        # Array elements live beyond the records. Zero any writes made by the
        # previous attempt before restoring the declared non-zero elements.
        self._bytes[start:stop, len(self.prepared.prefix):] = 0
        self._initialize(start, stop)

    def _initialize(self, start: int, stop: int) -> None:
        region = slice(start, stop)
        prefix = self.prepared.prefix
        self._bytes[region, :len(prefix)] = prefix
        self.headers["descriptor"][region] = self.tables.descriptor.ctypes.data
        self.headers["seed"][region] = self.seeds[region]
        self.headers["trial_index"][region] = self._indices[region]
        for key, offset in self.prepared.references:
            self.field(key)[region] = self._addresses[region] + offset
        for key, pointers in self._members.items():
            self.field(key)[region] = pointers.ctypes.data + self._indices[region] * pointers.strides[0]
        for key, values in self.columns.scalars:
            target = self.field(key)
            if start == 0 and stop == len(self.blocks):
                target.reshape(self.columns.points, self.reps)[:] = values[:, None]
            else:
                target[region] = values[self._indices[region] // self.reps]
        for array in self.columns.arrays:
            model, name = array.key
            lengths = self._records[model][f"{name}_length"]
            for part, option in _segments(array.options, self.reps, start, stop):
                lengths[part] = option.length
                if option.values is not None:
                    stride = self.blocks.dtype.itemsize
                    dtype = option.values.dtype
                    elements = np.ndarray(
                        (part.stop - part.start, option.length), dtype=dtype,
                        buffer=self.blocks, offset=part.start * stride + array.offset,
                        strides=(stride, dtype.itemsize))
                    elements[:] = option.values
        for offset, state in self.prepared.solvers:
            self._bytes[region, offset:offset + len(state)] = state
        self.predictions.clear()
        for binding in self.inputs:
            binding.bind(self.seeds, self.reps, start, stop, self.predictions)

    def check_replays(self) -> int:
        """Fail otherwise successful trials that left recorded requests unused."""
        failed = 0
        for binding, logs in self._recorded:
            unused = ((binding.slots["kind"] == INPUT_REPLAY) &
                      (logs["read"] != logs["bytes"]) & (self.headers["status"] == TrialStatus.OK))
            if unused.any():
                self.headers["status"][unused] = TrialStatus.FAILED
                reason = f"{binding.column.label}: unused recorded predictions"
                self.headers["failure"]["error"][unused] = reason.encode()
                failed += int(unused.sum())
        return failed

    def release_logs(self) -> None:
        for _, logs in self._recorded:
            release_prediction_logs(logs)
