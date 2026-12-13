"""External, replication-seeded generators. No training data or base class required."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol, overload, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cimba.modeling import IndexedInput, Input, Series
from .sources import (
    InputError, checked_array, trace_rng, validate_length, validate_policy, validate_tag,
)


@runtime_checkable
class ScenarioGenerator(Protocol):
    """Produce one trajectory, optionally with several columns."""

    def generate(self, rng: np.random.Generator, length: int, /) -> NDArray[Any]: ...


@runtime_checkable
class BatchScenarioGenerator(Protocol):
    """Produce one independent trajectory per generator in the supplied order."""

    def generate_batch(
        self, rngs: Sequence[np.random.Generator], length: int, /
    ) -> NDArray[Any]: ...


@dataclass(frozen=True, eq=False)
class Scenario:
    """One generation request for all columns, even when only some are bound."""

    generator: Callable[[np.random.Generator, int], ArrayLike] | ScenarioGenerator | BatchScenarioGenerator
    columns: tuple[str, ...]
    length_hint: int | None
    tag: str | None
    metadata: dict[str, Any]
    prefix_stable: bool
    on_exhausted: str
    record: bool
    max_length: int | None

    @property
    def name(self) -> str:
        generator = self.generator
        name = getattr(generator, "__qualname__", None)
        if name:
            return f"{getattr(generator, '__module__', type(generator).__module__)}.{name}"
        return f"{type(generator).__module__}.{type(generator).__qualname__}"

    def generate(self, rngs: Sequence[np.random.Generator], length: int) -> NDArray[np.float64]:
        """Normalize to (replication, [column,] position) for contiguous reads."""
        validate_length("length", length, optional=False)
        if self.max_length is not None and length > self.max_length:
            raise InputError(f"{self.name}: invalid scenario length {length}")
        shape = (length, len(self.columns)) if self.columns else (length,)
        batch_shape = (len(rngs), *shape)
        name = self.name
        batch = getattr(self.generator, "generate_batch", None)
        if callable(batch):
            values = checked_array(batch(rngs, length), batch_shape, name)
        else:
            draw = getattr(self.generator, "generate", None)
            if not callable(draw):
                if not callable(self.generator):
                    raise InputError(f"{self.name}: generator is no longer callable")
                draw = self.generator
            values = np.empty(batch_shape, dtype=np.float64)
            for i, rng in enumerate(rngs):
                values[i] = checked_array(draw(rng, length), shape, name)
        return values.swapaxes(1, 2) if self.columns else values


@dataclass(frozen=True, eq=False)
class ScenarioSource(Input[Any], Series[Any], IndexedInput[Any]):
    """One bindable column of a scenario, also usable as a RowSource."""

    scenario: Scenario
    column: int = 0

    def __post_init__(self) -> None:
        if (isinstance(self.column, bool) or not isinstance(self.column, int)
                or not 0 <= self.column < max(1, len(self.scenario.columns))):
            raise InputError("invalid scenario column")

    @property
    def on_exhausted(self) -> str:
        return self.scenario.on_exhausted

    @property
    def prefix_stable(self) -> bool:
        return self.scenario.prefix_stable

    @property
    def tag(self) -> str | None:
        return self.scenario.tag

    @property
    def max_length(self) -> int | None:
        return self.scenario.max_length

    @property
    def length_hint(self) -> int | None:
        return self.scenario.length_hint

    def generate(self, rngs: Sequence[np.random.Generator], length: int) -> NDArray[np.float64]:
        values = self.scenario.generate(rngs, length)
        return values[:, self.column] if self.scenario.columns else values

    def describe(self) -> dict[str, Any]:
        plan = self.scenario
        return {
            "version": 1, "method": "generated", "generator": plan.name,
            "metadata": deepcopy(plan.metadata), "tag": self.tag,
            "column": plan.columns[self.column] if plan.columns else None,
            "columns": plan.columns, "length": self.length_hint,
            "prefix_stable": self.prefix_stable, "record": plan.record,
            "max_length": self.max_length, "on_exhausted": self.on_exhausted,
        }


class ScenarioColumns(Mapping[str, ScenarioSource]):
    """Named columns backed by the same joint scenario."""

    def __init__(self, scenario: Scenario):
        self._scenario = scenario
        self._members = {name: ScenarioSource(scenario, i)
                         for i, name in enumerate(scenario.columns)}

    def __getitem__(self, key: str) -> ScenarioSource:
        return self._members[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._members)

    def __len__(self) -> int:
        return len(self._members)

    def _sample(self, seed: int, n: int) -> NDArray[np.float64]:
        plan = self._scenario
        rng = trace_rng(seed, plan.tag or "check_input")
        length = plan.length_hint or min(n, plan.max_length or n)
        return plan.generate([rng], length)[0].T[:n]


@overload
def generated(
    generator: Callable[[np.random.Generator, int], ArrayLike] | ScenarioGenerator | BatchScenarioGenerator, *,
    length: int | None = None, columns: None = None,
    tag: str | None = None, metadata: Mapping[str, Any] | None = None,
    prefix_stable: bool = False, on_exhausted: str = "fail", record: bool = False,
    max_length: int | None = None,
) -> ScenarioSource: ...


@overload
def generated(
    generator: Callable[[np.random.Generator, int], ArrayLike] | ScenarioGenerator | BatchScenarioGenerator, *,
    length: int | None = None, columns: Sequence[str],
    tag: str | None = None, metadata: Mapping[str, Any] | None = None,
    prefix_stable: bool = False, on_exhausted: str = "fail", record: bool = False,
    max_length: int | None = None,
) -> ScenarioColumns: ...


def generated(
    generator: Callable[[np.random.Generator, int], ArrayLike] | ScenarioGenerator | BatchScenarioGenerator, *,
    length: int | None = None, columns: Sequence[str] | None = None,
    tag: str | None = None, metadata: Mapping[str, Any] | None = None,
    prefix_stable: bool = False, on_exhausted: str = "fail", record: bool = False,
    max_length: int | None = None,
) -> ScenarioSource | ScenarioColumns:
    """Bind a function (rng, n) returning n values or an (n, columns) array.

    Objects with generate_batch(rngs, n) or generate(rng, n) retain priority
    in that order. Use only the supplied RNG for reproducible replication paths.

    A finite Series or IndexedInput can supply the horizon. For sequences and
    unbounded windows pass length explicitly. Extension requires prefix stability.
    """
    if not (callable(generator) or callable(getattr(generator, "generate", None))
            or callable(getattr(generator, "generate_batch", None))):
        raise InputError("generator must be callable or implement generate or generate_batch")
    validate_tag(tag)
    validate_length("length", length)
    validate_length("max_length", max_length)
    if not isinstance(prefix_stable, bool) or not isinstance(record, bool):
        raise InputError("prefix_stable and record must be booleans")
    validate_policy(on_exhausted, extend=prefix_stable)
    if max_length is not None and length is not None and length > max_length:
        raise InputError("length exceeds max_length")
    if columns is not None and not isinstance(columns, Sequence):
        raise InputError("columns must be a sequence of names")
    names = () if columns is None else tuple(columns)
    if columns is not None and (
        isinstance(columns, str) or not names
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(set(names)) != len(names)
    ):
        raise InputError("columns must contain unique, non-empty names")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise InputError("metadata must be a mapping")
    plan = Scenario(generator, names, length, tag, deepcopy(dict(metadata or {})),
                    prefix_stable, on_exhausted, record, max_length)
    return ScenarioColumns(plan) if names else ScenarioSource(plan)
