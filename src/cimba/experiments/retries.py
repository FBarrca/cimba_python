"""Grow exhausted rows, then retry contiguous trials in their original blocks."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

from cimba.engine.abi import InputStatus, TrialStatus

from .bindings import TrialBlocks
from .inputs import RowRequest
from .rows import RowCache

_MAX_EXTENSIONS = 6


def _failed(trials: TrialBlocks, index: int, reason: str) -> bool:
    trials.headers["status"][index] = TrialStatus.FAILED
    trials.headers["error"][index] = reason.encode()
    return False


def _extend(trials: TrialBlocks, index: int, cache: RowCache, memory: int) -> bool:
    point = index // trials.reps
    seed = int(trials.seeds[index])
    for binding in trials.inputs:
        if binding.slots["status"][index] == InputStatus.EXHAUSTED:
            targets = [binding]
            break
    else:
        # A spawned clone has no slot in this tree. Grow every generated
        # input of its point, preserving every previously consumed prefix.
        targets = [b for b in trials.inputs if b.column.at(point).request is not None]
    if not targets:
        return _failed(trials, index, "input extension requested without a row source")
    for binding in targets:
        request = binding.column.at(point).request
        label = binding.column.label
        if (request is None or not request.source.prefix_stable or
                (binding.extended is not None and binding.extended[index] >= _MAX_EXTENSIONS)):
            return _failed(trials, index, f"{label}: extension limit reached")
        old = binding.current(index, request, seed).values
        length = len(old) * 2
        maximum = request.source.max_length
        if maximum is not None and length > maximum:
            return _failed(trials, index, f"{label}: source maximum length reached")
        extended = RowRequest(request.source, request.tag, length)
        row = cache.extend(extended, seed, memory)
        if not np.array_equal(row.values[:len(old)], old):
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
