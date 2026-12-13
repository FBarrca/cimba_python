"""Plan replication chunks and own the generated rows used by a run."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Set
from dataclasses import dataclass

import numpy as np

from .inputs import InputColumn, RowRequest
from .settings import ExperimentConfigError


class Row:
    """Keep the owner and address together for every use of a generated row."""

    __slots__ = ("values", "address")

    def __init__(self, values: np.ndarray):
        values.flags.writeable = False
        self.values = values
        self.address = values.ctypes.data


@dataclass(eq=False, slots=True)
class RowBatch:
    """Keep row owners with the optional vector of addresses in trial order."""

    by_seed: dict[int, Row]
    addresses: np.ndarray | None = None


Rows = dict[RowRequest, RowBatch]


@dataclass(frozen=True, eq=False, slots=True)
class _SeedOrder:
    """Every request uses this same sequence, possibly shared across points."""

    requests: tuple[RowRequest, ...]
    seeds: np.ndarray


@dataclass(frozen=True)
class Chunk:
    replications: slice
    requests: dict[RowRequest, set[int]] | _SeedOrder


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
        self._all_points = all(isinstance(p, slice) for p in self._positions.values())

    def chunks(self, seeds: np.ndarray, memory: int) -> Iterator[Chunk]:
        reps = seeds.shape[1]
        if not self._positions:
            yield Chunk(slice(0, reps), {})
            return
        # All points can share a stream, including when explicit seeds were
        # supplied. In that case every request uses just the first row.
        common = len(seeds) == 1 or np.all(seeds == seeds[0])
        # The upper bound avoids building incremental sets for large budgets.
        bound = self._common_bytes if common else self._max_bytes
        if bound * reps <= memory:
            if common or self._all_points:
                order = seeds[0] if common else seeds.ravel()
                yield Chunk(slice(0, reps), _SeedOrder(tuple(self._positions), order))
                return
            yield Chunk(slice(0, reps), {
                request: set(seeds[points].ravel().tolist())
                for request, points in self._positions.items()})
            return
        positions = ({request: slice(0, 1) for request in self._positions}
                     if common else self._positions)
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
        self._last: tuple[_SeedOrder, Rows] | None = None
        self.nbytes = 0

    def trim(self, memory: int) -> None:
        while self.nbytes > memory:
            self._last = None
            _, row = self._rows.popitem(last=False)
            self.nbytes -= row.values.nbytes

    def _store(self, request: RowRequest, seed: int, values: np.ndarray, memory: int) -> Row:
        row = Row(values)
        if values.nbytes <= memory:
            self._rows[request, seed] = row
            self.nbytes += values.nbytes
            self.trim(memory)
        return row

    def fetch(self, requests: Mapping[RowRequest, Set[int]] | _SeedOrder, memory: int) -> Rows:
        """Reuse only an unchanged, fully resident initial assignment."""
        self.trim(memory)
        if not requests:
            return {}
        if not isinstance(requests, _SeedOrder):
            self._last = None
            return self._fetch({req: sorted(seeds) for req, seeds in requests.items()}, memory)[0]
        if self._last is not None:
            previous, rows = self._last
            if (previous.requests == requests.requests
                    and np.array_equal(previous.seeds, requests.seeds)):
                return rows
            # Drop the old pins before loading replacements. Otherwise the
            # local variable keeps every evicted row alive until _fetch returns.
            del previous, rows
        self._last = None

        # Generate in sorted order and bind in trial order. Short lists are
        # cheaper to walk directly than to build NumPy's inverse index.
        if len(requests.seeds) < 128:
            order: list[int] = requests.seeds.tolist()
            keys = sorted(set(order))
            inverse = None
        else:
            unique, inverse = np.unique(requests.seeds, return_inverse=True)
            keys = order = unique.tolist()
        rows, mixed = self._fetch(dict.fromkeys(requests.requests, keys), memory)
        for batch in rows.values():
            addresses = np.fromiter((batch.by_seed[seed].address for seed in order),
                                    dtype=np.uintp, count=len(order))
            batch.addresses = addresses if inverse is None else addresses[inverse]
        # Hits are pinned before misses. A mixed fetch needs one more
        # pass in sorted order before the LRU order is stable.
        if not mixed:
            self._last = _SeedOrder(requests.requests, requests.seeds.copy()), rows
        return rows

    def _fetch(self, requests: Mapping[RowRequest, list[int]], memory: int) -> tuple[Rows, bool]:
        """Pin cache hits before inserting misses."""
        rows = {req: RowBatch({}) for req in requests}
        missing: dict[RowRequest, list[int]] = {}
        if self._rows:
            for request, seeds in requests.items():
                present = rows[request].by_seed
                absent = []
                for seed in seeds:
                    key = request, seed
                    row = self._rows.get(key)
                    if row is None:
                        absent.append(seed)
                    else:
                        self._rows.move_to_end(key)
                        present[seed] = row
                if absent:
                    missing[request] = absent
        else:
            missing.update(requests)

        mixed = bool(missing) and any(batch.by_seed for batch in rows.values())
        for req, seeds in missing.items():
            matrix = req.generate(seeds)
            present = rows[req].by_seed
            for i, seed in enumerate(seeds):
                # Each cache entry must be independently evictable.
                present[seed] = self._store(req, seed, matrix[i].copy(), memory)
            del matrix
        return rows, mixed

    def extend(self, request: RowRequest, seed: int, memory: int) -> Row:
        self._last = None
        key = request, seed
        row = self._rows.get(key)
        if row is not None:
            self._rows.move_to_end(key)
            return row
        values = request.generate([seed])[0].copy()
        return self._store(request, seed, values, memory)
