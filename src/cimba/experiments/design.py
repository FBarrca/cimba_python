"""Expand swept fields and decisions without copying a whole tree per point."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.random import SeedSequence

from cimba.inputs.sources import DistributionSource, EmptySource
from cimba.modeling import Decision, Model, Sweep
from cimba.schema import Assembly, Field, ModelDefinitionError, scalar_value

Key = tuple[Model, str]


@dataclass(frozen=True)
class DesignPoint:
    index: int
    levels: MappingProxyType
    bindings: MappingProxyType[tuple[Model, str], Any]


class _Bindings(Mapping[Key, Any]):
    """Read-only point view. All points share the same ordered keys and columns."""

    __slots__ = ("fixed", "columns", "index")

    def __init__(self, fixed, columns, index):
        self.fixed = fixed
        self.columns = columns
        self.index = index

    def __getitem__(self, key):
        if key in self.columns:
            return self.columns[key][self.index]
        return self.fixed[key]

    def __len__(self):
        return len(self.fixed)

    def __iter__(self):
        return iter(self.fixed)

    def __reversed__(self):
        return reversed(self.fixed)

    def __repr__(self):
        return repr(self.copy())

    def __or__(self, other):
        return self.copy() | other

    def __ror__(self, other):
        return other | self.copy()

    def copy(self):
        return dict(self)


def _axes(value):
    if isinstance(value, Sweep):
        yield value
    elif isinstance(value, DistributionSource):
        for _, parameter in value.parameters:
            if isinstance(parameter, Sweep):
                yield parameter


def _resolve(value, field, levels):
    if isinstance(value, Decision):
        return value.value(levels[value.root])
    if isinstance(value, Sweep):
        value = value.values[levels[value.axis]]
        if isinstance(value, DistributionSource) and any(_axes(value)):
            raise ModelDefinitionError(
                f"{field.name}: use a source sweep or a parameter sweep, not nested sweeps")
    if field.kind == "input" and field.optional and value is None:
        return EmptySource()
    if isinstance(value, DistributionSource) and any(_axes(value)):
        return replace(value, parameters=tuple(
            (key, parameter.values[levels[parameter.axis]]
             if isinstance(parameter, Sweep) else parameter)
            for key, parameter in value.parameters))
    return value


class DesignTemplate:
    """Fixed bindings and the fields to expand for each batch of levels."""

    def __init__(self, assembly: Assembly, *, decisions: bool):
        self.fixed: dict[Key, Any] = {}
        self.varied: dict[Key, tuple[Field, str, Any]] = {}
        self.sweeps: dict[int, Sweep] = {}
        self.decisions = decisions
        for instance in assembly.instances:
            for field in instance.schema.fields:
                key = instance.model, field.name
                value = instance.values[field.name]
                path = f"{instance.label}.{field.name}"
                axes = tuple(_axes(value))
                if axes and decisions:
                    raise ModelDefinitionError(f"{path}: sweeps are not supported in Optimization")
                for axis in axes:
                    previous = self.sweeps.setdefault(axis.axis, axis)
                    if len(previous.values) != len(axis.values):
                        raise ValueError("linked sweeps must have equal lengths")
                if axes or isinstance(value, Decision):
                    self.varied[key] = field, path, value
                    # Keep every key in declaration order, even varied fields.
                    self.fixed[key] = None
                else:
                    self.fixed[key] = self._validated(field, path, value)

    def _validated(self, field: Field, path: str, value):
        if field.kind in {"param", "field"}:
            scalar = scalar_value(field, value, path)
            # Optimizer candidates expose the field's decoded Python type.
            if self.decisions:
                return scalar
        return value

    def expand(self, axes, levels: Sequence[dict]) -> Design:
        columns = {
            key: tuple(self._validated(field, path, _resolve(value, field, row))
                       for row in levels)
            for key, (field, path, value) in self.varied.items()
        }
        points = tuple(DesignPoint(i, MappingProxyType(row),
                                   MappingProxyType(_Bindings(self.fixed, columns, i)))
                       for i, row in enumerate(levels))
        return Design(MappingProxyType(axes), points)


@dataclass(frozen=True)
class Design:
    axes: MappingProxyType
    points: tuple[DesignPoint, ...]
    # Only focused runs need a map from result rows to original trials.
    selection: tuple[tuple[int, int], ...] | None = None

    @classmethod
    def of(cls, assembly: Assembly) -> "Design":
        for instance, field, _ in assembly.decisions():
            raise ModelDefinitionError(
                f"{instance.label}.{field.name}: a decision has no value; "
                "run cb.Optimization or assign a value")
        template = DesignTemplate(assembly, decisions=False)
        axes = template.sweeps
        positions = product(*(range(len(axis.values)) for axis in axes.values()))
        return template.expand(axes, [dict(zip(axes, row)) for row in positions])

    def _focus(self, trials: tuple[tuple[int, int], ...]) -> Design:
        return replace(self._select([p for p, _ in trials]), selection=trials)

    def _select(self, positions: Sequence[int]) -> Design:
        selection = None if self.selection is None else tuple(self.selection[i] for i in positions)
        return Design(self.axes, tuple(replace(self.points[old], index=i)
                                       for i, old in enumerate(positions)), selection)

    def coordinate(self, point: int, replication: int) -> tuple[int, int]:
        """Map result indices to the trial selected by the caller."""
        return (point, replication) if self.selection is None else self.selection[point]

    def levels(self, sweep: Sweep | Decision) -> tuple[Any, ...]:
        if isinstance(sweep, Decision):
            if sweep.root not in self.axes:
                raise KeyError("decision does not belong to this design")
            return tuple(sweep.value(point.levels[sweep.root]) for point in self.points)
        if sweep.axis not in self.axes:
            raise KeyError("sweep does not belong to this design")
        return tuple(sweep.values[point.levels[sweep.axis]] for point in self.points)


def trial_seed(seed: int, replication: int, point: int = 0,
               *, seeding: str = "common") -> int:
    if seeding not in {"common", "independent"}:
        raise ValueError("seeding must be 'common' or 'independent'")
    entropy = [int(seed), int(replication)]
    if seeding == "independent":
        entropy.append(int(point))
    return int(SeedSequence(entropy).generate_state(1, dtype=np.uint64)[0])


def seed_grid(seed: int, replications: int, *, points: int = 1,
              seeding: str = "common") -> np.ndarray:
    """Derive a dense grid with the same coordinates as ``trial_seed``.

    NumPy accepts a packed uint32 entropy vector directly. Split the base
    seed into low words once and reuse the coordinate slots. Each sequence
    still mixes its own entropy independently.
    """
    rows = 1 if seeding == "common" else points
    seed = int(seed)
    if (seeding not in {"common", "independent"} or seed < 0
            or max(rows, replications) > 1 << 32):
        # Preserve scalar validation and arbitrary-width coordinate handling.
        return np.fromiter(
            (trial_seed(seed, r, p, seeding=seeding)
             for p in range(rows) for r in range(replications)),
            dtype=np.uint64, count=rows * replications).reshape(rows, replications)

    width = max(1, (seed.bit_length() + 31) // 32)
    entropy = np.empty(width + (1 if seeding == "common" else 2), dtype=np.uint32)
    entropy[:width] = np.frombuffer(seed.to_bytes(4 * width, "little"), dtype="<u4")
    # SeedSequence packs each uint64 as two consecutive uint32 words, low
    # word first. Write the pairs directly, avoiding one cast per sequence.
    words = np.empty((rows, replications, 2), dtype="<u4")
    for point in range(rows):
        if seeding == "independent":
            entropy[-1] = point
        for rep in range(replications):
            entropy[width] = rep
            words[point, rep] = SeedSequence(entropy).generate_state(2)
    return words.view("<u8").reshape(rows, replications).astype(np.uint64, copy=False)
