"""Resolve a field's stream, initial row length and native parameters once."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, isfinite

import numpy as np

from cimba.engine.abi import DISTRIBUTIONS, POLICIES
from cimba.engine.runtime import PackedDistribution
from cimba.inputs import dist
from cimba.inputs.sources import (
    DistributionSource, EmptySource, GeneratedRows, InputError, Source, TraceSource, trace_rng,
)
from cimba.schema import Field, Instance, ModelDefinitionError

from .design import Design, Key, _axes
from .settings import Window


@dataclass(frozen=True, eq=False)
class RowRequest:
    """A row is shared only by the same source object, stream, length and seed."""

    source: GeneratedRows
    tag: str
    length: int

    def __hash__(self) -> int:
        return hash((id(self.source), self.tag, self.length))

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, RowRequest) and self.source is other.source
                and self.tag == other.tag and self.length == other.length)

    @property
    def nbytes(self) -> int:
        return self.length * np.dtype(np.float64).itemsize

    def generate(self, seeds: Sequence[int]) -> np.ndarray:
        rngs = [trace_rng(seed, self.tag) for seed in seeds]
        rows = np.asarray(self.source.generate(rngs, self.length), dtype=np.float64)
        # A custom generate() can bypass GeneratedRows._checked_row(). Validate
        # the batch before native code receives a pointer and a declared length.
        if (rows.shape != (len(seeds), self.length) or
                (type(self.source) is not GeneratedRows and not np.isfinite(rows).all())):
            raise InputError(f"{self.source.method}: generator returned invalid rows")
        return rows


@dataclass(frozen=True, eq=False)
class InputSpec:
    """Self-contained input description retained by replay, free of trial addresses."""

    source: Source
    policy: int
    request: RowRequest | None = None
    distribution: PackedDistribution | None = None
    nonce: int = 0

    def replay(self, seed: int, count: int) -> np.ndarray:
        if self.distribution is not None:
            return self.distribution.rows(seed ^ self.nonce, count)
        if self.request is not None:
            replay = RowRequest(self.request.source, self.request.tag, max(1, count))
            return replay.generate([seed])[0, :count]
        if isinstance(self.source, TraceSource):
            return self.source.values
        if isinstance(self.source, EmptySource):
            return np.empty(0, dtype=np.float64)
        raise ValueError("unsupported source")


def _pack(source: DistributionSource, label: str) -> PackedDistribution:
    parameters = dict(source.parameters)
    try:
        getattr(dist, source.method)(**parameters)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ModelDefinitionError(
            f"{label}: invalid {source.method} source: {exc}") from exc
    code = DISTRIBUTIONS[source.method]
    if source.method in {"categorical", "hyperexponential", "hypoexponential"}:
        items = parameters["values" if source.method == "categorical" else "means"]
        data = np.array(items, dtype=np.float64)
        if source.method != "hypoexponential":
            data = np.concatenate((data, parameters["probabilities"]))
        data.flags.writeable = False
        return PackedDistribution(code, (), data, len(items))
    return PackedDistribution(code, tuple(parameters.values()))


@dataclass(frozen=True)
class InputColumn:
    key: Key
    label: str
    specs: tuple[InputSpec, ...]

    def at(self, point: int) -> InputSpec:
        return self.specs[0 if len(self.specs) == 1 else point]


class InputField:
    """Requirements of a slot at its actual path in a selected tree."""

    def __init__(self, instance: Instance, field: Field, window: Window):
        self.key = instance.model, field.name
        self.label = f"{instance.label}.{field.name}"
        self.varied = any(_axes(instance.values[field.name]))
        self.required = 1
        if field.kind == "series" and isfinite(window.duration):
            assert field.step is not None
            end = window.warmup + window.duration + window.cooldown
            self.required = max(1, ceil((end - field.origin) / field.step))
        self._specs: dict[int, InputSpec] = {}

    def column(self, design: Design) -> InputColumn:
        points = design.points if self.varied else design.points[:1]
        specs = tuple(self._resolve(point.bindings[self.key]) for point in points)
        return InputColumn(self.key, self.label, specs)

    def _resolve(self, source: Source) -> InputSpec:
        # Cached specs hold the source itself, so its identity cannot be reused.
        existing = self._specs.get(id(source))
        if existing is not None:
            return existing
        policy = POLICIES[source.on_exhausted]
        if isinstance(source, DistributionSource):
            tag = source.tag if source.tag is not None else self.label
            nonce = int.from_bytes(sha256(tag.encode()).digest()[:8], "little")
            spec = InputSpec(source, policy, distribution=_pack(source, self.label),
                             nonce=nonce)
        elif isinstance(source, GeneratedRows):
            length = max(self.required, source.length_hint or 1024)
            if source.max_length is not None:
                length = min(length, source.max_length)
            spec = InputSpec(source, policy, RowRequest(source, source.tag or self.label, length))
        else:
            if (isinstance(source, TraceSource) and source.on_exhausted == "fail"
                    and len(source.values) < self.required):
                raise ModelDefinitionError(
                    f"{self.label}: trace has {len(source.values)} rows, needs {self.required}")
            spec = InputSpec(source, policy)
        self._specs[id(source)] = spec
        return spec
