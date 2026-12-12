"""Plan replication chunks and own the generated rows used by a run."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Set
from dataclasses import dataclass

import numpy as np

from cimba.inputs.bootstrap import _joint_panel

from .inputs import InputColumn, RowRequest
from .settings import ExperimentConfigError


class Row:
    """Keep the owner and address together for every use of a generated row."""

    __slots__ = ("values", "address")

    def __init__(self, values: np.ndarray):
        values.flags.writeable = False
        self.values = values
        self.address = values.ctypes.data


Rows = dict[RowRequest, dict[int, Row]]


@dataclass(frozen=True)
class Chunk:
    replications: slice
    requests: dict[RowRequest, set[int]]


class RowSchedule:
    """The budget counts distinct initial rows, including shared explicit seeds."""

    def __init__(self, columns: tuple[InputColumn, ...], points: int):
        positions: dict[RowRequest, set[int] | None] = {}
        for column in columns:
            for i, spec in enumerate(column.specs):
                request = spec.request
                if request is None:
                    continue
                if len(column.specs) == 1:
                    positions[request] = None
                else:
                    users = positions.setdefault(request, set())
                    if users is not None:
                        users.add(i)
        # A constant source costs one slice even for a million-point design.
        self._positions: dict[RowRequest, slice | np.ndarray] = {}
        self._common_bytes = self._max_bytes = 0
        for request, users in positions.items():
            count = points if users is None else len(users)
            self._common_bytes += request.nbytes
            self._max_bytes += count * request.nbytes
            self._positions[request] = (slice(None) if users is None or count == points
                                        else np.asarray(sorted(users), dtype=np.intp))

    def chunks(self, seeds: np.ndarray, memory: int) -> Iterator[Chunk]:
        reps = seeds.shape[1]
        if not self._positions:
            yield Chunk(slice(0, reps), {})
            return
        # All points can share a stream, including when explicit seeds were
        # supplied. In that case every request uses just the first row.
        common = len(seeds) == 1 or np.all(seeds == seeds[0])
        positions = ({request: slice(0, 1) for request in self._positions}
                     if common else self._positions)
        # The upper bound avoids building incremental sets for large budgets.
        bound = self._common_bytes if common else self._max_bytes
        if bound * reps <= memory:
            if common:
                unique = set(seeds[0].tolist())
                yield Chunk(slice(0, reps), dict.fromkeys(positions, unique))
                return
            yield Chunk(slice(0, reps), {
                request: set(seeds[points].ravel().tolist())
                for request, points in positions.items()})
            return
        start = used = 0
        active: dict[RowRequest, set[int]] = {req: set() for req in positions}
        for r in range(reps):
            current = {req: set(seeds[points, r].tolist())
                       for req, points in positions.items()}
            extra = sum(req.nbytes * len(values - active[req])
                        for req, values in current.items())
            if used + extra > memory:
                size = sum(req.nbytes * len(values) for req, values in current.items())
                if size > memory:
                    raise ExperimentConfigError(
                        f"input_memory={memory} cannot hold one replication ({size} bytes)")
                yield Chunk(slice(start, r), active)
                start, used, active = r, size, current
            else:
                for req, values in current.items():
                    active[req].update(values)
                used += extra
        yield Chunk(slice(start, reps), active)


class RowCache:
    """Byte-bounded LRU shared across trees. Active chunks pin their own rows."""

    def __init__(self):
        self._rows: OrderedDict[tuple[RowRequest, int], Row] = OrderedDict()
        self.nbytes = 0

    def trim(self, memory: int) -> None:
        while self.nbytes > memory:
            _, row = self._rows.popitem(last=False)
            self.nbytes -= row.values.nbytes

    def _store(self, request: RowRequest, seed: int, values: np.ndarray, memory: int) -> Row:
        row = Row(values)
        if values.nbytes <= memory:
            self._rows[request, seed] = row
            self.nbytes += values.nbytes
            self.trim(memory)
        return row

    def fetch(self, requests: Mapping[RowRequest, Set[int]], memory: int) -> Rows:
        """Pin cache hits before inserting misses, even across a panel's columns."""
        self.trim(memory)
        rows: Rows = {}
        missing: dict[RowRequest, list[int]] = {}
        for request, seeds in requests.items():
            present = rows[request] = {}
            for seed in sorted(seeds):
                key = request, seed
                if key in self._rows:
                    self._rows.move_to_end(key)
                    present[seed] = self._rows[key]
                else:
                    missing.setdefault(request, []).append(seed)

        panels = {}
        for req, seeds in missing.items():
            panel = _joint_panel(req.source)
            if panel is not None:
                panels.setdefault((panel, req.tag, req.length), {})[req.source] = seeds
                continue
            matrix = req.generate(seeds)
            for i, seed in enumerate(seeds):
                # Each cache entry must be independently evictable.
                rows[req][seed] = self._store(req, seed, matrix[i].copy(), memory)
            del matrix
        for (panel, tag, length), members in panels.items():
            for source, seed, row in panel.generate(members, tag, length):
                req = RowRequest(source, tag, length)
                rows[req][seed] = self._store(req, seed, row, memory)
        return rows

    def extend(self, request: RowRequest, seed: int, memory: int) -> Row:
        key = request, seed
        if key in self._rows:
            self._rows.move_to_end(key)
            return self._rows[key]
        return self.fetch({request: {seed}}, memory)[request][seed]
