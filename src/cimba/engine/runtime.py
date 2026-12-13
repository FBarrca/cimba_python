"""The only Python-to-C host call site for trial execution."""

from __future__ import annotations

import ctypes
import operator
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .abi import CAPTURE_SERIES, INPUT_DISTRIBUTION, INPUT_SLOT, InputStatus
from .library import load

SamplePair = tuple[np.ndarray, np.ndarray]
Captured = dict[int, list[SamplePair | None]]


def worker_limit(workers: int | None) -> int:
    """Resolve the requested limit once under the experiment execution lock."""
    if workers is None:
        # Reset the process-wide limit and ask the engine for its default.
        return int(load().cimba_threads_use(0))
    count = operator.index(workers)
    if not 0 < count < 2**32:
        raise ValueError("workers must be positive and fit in uint32")
    return count


def run_blocks(blocks: np.ndarray, *, workers: int) -> int:
    if not blocks.flags.c_contiguous:
        raise ValueError("trial blocks must be contiguous")
    return int(load().cpy_run(blocks.ctypes.data, len(blocks), blocks.dtype.itemsize, workers))


def prediction_bytes(logs: np.ndarray) -> list[bytes]:
    """Copy the final recordings while their native buffers are still live."""
    return [ctypes.string_at(int(address), int(size)) if size else b""
            for address, size in zip(logs["data"], logs["bytes"])]


def release_prediction_logs(logs: np.ndarray) -> None:
    load().cpy_prediction_logs_release(logs.ctypes.data, len(logs))


def seed_input(address: int, seed: int) -> None:
    load().cpy_input_seed(address, seed)


def seed_inputs(slots: np.ndarray, seeds: np.ndarray) -> None:
    """Seed a strided column of slots in one native call."""
    seeds = np.ascontiguousarray(seeds, dtype=np.uint64)
    if slots.ndim != 1 or seeds.shape != slots.shape:
        raise ValueError("input slots and seeds must be matching vectors")
    load().cpy_inputs_seed(slots.ctypes.data, slots.strides[0],
                           seeds.ctypes.data, len(slots))


class CaptureBatch:
    """Own the native captures of a chunk until every pointer has been released.

    Successful trials can leave captures in their headers even when another
    trial needs a retry. The scope begins before the first native call.
    """

    def __init__(self, headers: np.ndarray, entity_count: int, indices: tuple[int, ...]):
        self._addresses = headers["capture"]
        self._entity_count = entity_count
        self._indices = indices
        self._next = 0

    def __enter__(self) -> CaptureBatch:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._indices:
            while self._next < len(self._addresses):
                self._release_current()

    def _release_current(self) -> None:
        address = int(self._addresses[self._next])
        if address:
            load().cpy_capture_release(address, self._entity_count)
            self._addresses[self._next] = 0
        self._next += 1

    def detach(self) -> Captured | None:
        """Transfer all successful captures, freeing each as soon as it is copied."""
        if not self._indices:
            return None
        # Native descriptors use entity indices. Store only requested series
        # and keep them in trial order for direct placement by the collector.
        captured: Captured = {i: [None] * len(self._addresses) for i in self._indices}
        while self._next < len(self._addresses):
            address = int(self._addresses[self._next])
            if address:
                for index, pair in self._read_trial(address):
                    captured[index][self._next] = pair
            self._release_current()
        return captured

    def _read_trial(self, address: int) -> Iterator[tuple[int, SamplePair]]:
        native = ctypes.c_uint8 * (self._entity_count * CAPTURE_SERIES.itemsize)
        descriptors = np.frombuffer(memoryview(native.from_address(address)), dtype=CAPTURE_SERIES)
        for index in self._indices:
            item = descriptors[index]
            count = int(item["count"])
            yield index, (_copy_samples(item["time"], count), _copy_samples(item["value"], count))


def _copy_samples(pointer: int, count: int) -> np.ndarray:
    if not pointer or not count:
        return np.empty(0, dtype=np.float64)
    native = (ctypes.c_double * count).from_address(int(pointer))
    return np.ctypeslib.as_array(native).copy()


@dataclass(frozen=True, eq=False)
class PackedDistribution:
    """Bind the same scalar or variable-length parameters for trials and replay."""

    code: int
    parameters: tuple[float, ...]
    data: np.ndarray | None = None
    count: int = 0

    def bind(self, slots: np.ndarray) -> None:
        slots["kind"] = INPUT_DISTRIBUTION
        slots["distribution"] = self.code
        if self.data is None:
            slots["parameters"][:, :len(self.parameters)] = self.parameters
        else:
            slots["data"] = self.data.ctypes.data
            slots["length"] = self.count

    def rows(self, seed: int, length: int) -> np.ndarray:
        if length < 0:
            raise ValueError("length must be nonnegative")
        slot = np.zeros(1, dtype=INPUT_SLOT)
        self.bind(slot)
        seed_input(slot.ctypes.data, seed)
        values = np.empty(length, dtype=np.float64)
        status = load().cpy_distribution_fill(slot.ctypes.data, values.ctypes.data, length)
        if status != InputStatus.OK:
            raise ValueError(f"failed to replay distribution {self.code}")
        return values
