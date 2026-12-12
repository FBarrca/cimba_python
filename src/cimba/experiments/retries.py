"""Grow exhausted rows, then retry contiguous trials in their original blocks."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

from cimba.engine.abi import TrialStatus
from cimba.inputs.sources import DEFAULT_MAX_LENGTH

from .bindings import TrialBlocks
from .inputs import RowRequest
from .rows import RowCache


def _failed(trials: TrialBlocks, index: int, reason: str) -> bool:
    trials.headers["status"][index] = TrialStatus.FAILED
    trials.headers["failure"]["error"][index] = reason.encode()
    return False


def _extend(trials: TrialBlocks, index: int, cache: RowCache, memory: int) -> bool:
    point = index // trials.reps
    seed = int(trials.seeds[index])
    # The origin travels with a copied handle, even across nested spawns.
    request_info = trials.headers["failure"]["retry"][index]
    binding = trials.inputs[int(request_info["binding"])]
    required = int(request_info["required_length"])
    request = binding.column.at(point).request
    label = binding.column.label
    if request is None or not request.source.prefix_stable:
        return _failed(trials, index, f"{label}: input does not support extension")
    old = binding.current(index, request, seed).values
    maximum = request.source.max_length or max(DEFAULT_MAX_LENGTH, request.length)
    if required > maximum:
        return _failed(trials, index,
                       f"{label}: requested length {required} exceeds maximum {maximum}")
    length = min(max(required, old.shape[-1] * 2), maximum)
    extended = RowRequest(request.source, request.tag, length)
    row = cache.extend(extended, seed, memory)
    if not np.array_equal(row.values[..., :old.shape[-1]], old):
        raise RuntimeError(f"{label}: source is not prefix-stable")
    binding.replace_row(index, row)
    return True


def _ranges(indices: list[int]) -> Iterator[tuple[int, int]]:
    if indices:
        start = previous = indices[0]
        for index in indices[1:]:
            if index != previous + 1:
                yield start, previous + 1
                start = index
            previous = index
        yield start, previous + 1


def retry(trials: TrialBlocks, cache: RowCache, memory: int,
          run: Callable[[int, int], None]) -> int:
    status = trials.headers["status"]
    pending = np.flatnonzero(status == TrialStatus.EXHAUSTED).tolist()
    error: Exception | None = None
    while pending:
        ready = []
        for index in pending:
            try:
                if _extend(trials, index, cache, memory):
                    ready.append(index)
            except Exception as exc:
                # Earlier trials may fail on a later doubling. Preserve the
                # exception a sequential, trial-ordered retry would report.
                error = exc
                break
        pending = []
        for start, stop in _ranges(ready):
            trials.reset(start, stop)
            run(start, stop)
            again = np.flatnonzero(status[start:stop] == TrialStatus.EXHAUSTED)
            pending.extend((again + start).tolist())
    if error is not None:
        raise error
    return sum(int(slot.extended.sum()) for slot in trials.inputs if slot.extended is not None)
