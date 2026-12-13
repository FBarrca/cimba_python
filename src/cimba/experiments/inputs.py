"""Resolve a field's stream, initial row length and native parameters once."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import floor, isfinite
from sys import float_info

import numpy as np

from cimba.engine.abi import DISTRIBUTIONS, POLICIES
from cimba.engine.runtime import PackedDistribution
from cimba.inputs import dist
from cimba.inputs.predictions import PredictionSource, PredictionTrace
from cimba.inputs.scenarios import Scenario, ScenarioSource
from cimba.inputs.sources import (
    DistributionSource, EmptySource, GeneratedRows, InputError, RowSource, Source, TraceSource,
    checked_array, trace_rng, validate_length, validate_policy, validate_tag,
)
from cimba.modeling import options
from cimba.schema import Field, Instance, ModelDefinitionError

from .design import Design, Key, _axes
from .settings import Window

# Sources that a running trial queries with features.
_PREDICTED = (PredictionSource, PredictionTrace)


@dataclass(frozen=True, eq=False)
class RowRequest:
    """A row is shared only by the same source object, stream, length and seed."""

    source: RowSource | Scenario
    tag: str
    length: int

    def __hash__(self) -> int:
        return hash((id(self.source), self.tag, self.length))

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, RowRequest) and self.source is other.source
                and self.tag == other.tag and self.length == other.length)

    @property
    def nbytes(self) -> int:
        width = max(1, len(self.source.columns)) if isinstance(self.source, Scenario) else 1
        return self.length * width * np.dtype(np.float64).itemsize

    def generate(self, seeds: Sequence[int]) -> np.ndarray:
        rngs = [trace_rng(seed, self.tag) for seed in seeds]
        rows = self.source.generate(rngs, self.length)
        # Exact built-ins validate while generating. Structural sources (including
        # overrides) cross the same validation boundary before native binding.
        if type(self.source) in (GeneratedRows, Scenario):
            return rows
        method = getattr(self.source, "method", type(self.source).__name__)
        return checked_array(rows, (len(seeds), self.length), method)


@dataclass(frozen=True, eq=False)
class InputSpec:
    """Self-contained input description retained by replay, free of trial addresses."""

    source: Source
    policy: int
    request: RowRequest | None = None
    distribution: PackedDistribution | None = None
    nonce: int = 0
    stream: str | None = None
    member: int = 0

    @property
    def predicted(self) -> bool:
        return isinstance(self.source, _PREDICTED)

    @property
    def record(self) -> bool:
        if isinstance(self.source, PredictionSource):
            return self.source.record
        if isinstance(self.source, PredictionTrace):
            return True
        return isinstance(self.source, ScenarioSource) and self.source.scenario.record

    def describe(self) -> dict:
        description = dict(self.source.describe())
        if self.stream is not None:
            description["stream"] = self.stream
        if self.request is not None:
            description["initial_length"] = self.request.length
        return description

    def replay(self, seed: int, count: int, *, length: int | None = None,
               prefix: bool = False) -> np.ndarray:
        if isinstance(self.source, TraceSource) and not prefix:
            # rows() historically returns the entire reference for traces.
            return self.source.values
        if not count:
            return np.empty(0, dtype=np.float64)
        if self.distribution is not None:
            return self.distribution.rows(seed ^ self.nonce, count)
        if self.request is not None:
            request = self.request
            if length is not None:
                request = RowRequest(request.source, request.tag, length)
            row = request.generate([seed])[0]
            values = row[self.member] if row.ndim == 2 else row
        elif isinstance(self.source, TraceSource):
            values = self.source.values
        else:
            raise ValueError("unsupported source")
        if self.policy == POLICIES["wrap"] and count > len(values):
            return np.resize(values, count)
        return values[:count]


def _pack(source: DistributionSource, label: str) -> PackedDistribution:
    try:
        if source.method not in DISTRIBUTIONS:
            raise InputError(f"unknown distribution {source.method!r}")
        supplied = dict(source.parameters)
        if len(supplied) != len(source.parameters):
            raise InputError("duplicate parameters")
        if any(_axes(source)):
            raise InputError("select one value of each parameter sweep before sampling")
        # Constructors supply defaults and establish native parameter order,
        # including for manually constructed DistributionSource instances.
        canonical = getattr(dist, source.method)(**supplied)
        parameters = dict(canonical.parameters)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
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


def _nonce(tag: str) -> int:
    return int.from_bytes(sha256(tag.encode()).digest()[:8], "little")


def distribution_spec(source: DistributionSource, label: str) -> InputSpec:
    """Resolve the same native sampler and stream for trials and diagnostics."""
    tag = source.tag or label
    return InputSpec(source, POLICIES[source.on_exhausted], distribution=_pack(source, label),
                     nonce=_nonce(tag), stream=tag)


@dataclass(frozen=True)
class InputColumn:
    key: Key
    label: str
    specs: tuple[InputSpec, ...]

    def at(self, point: int) -> InputSpec:
        return self.specs[0 if len(self.specs) == 1 else point]


def _series_length(end: float, origin: float, step: float, label: str) -> int:
    """Count buckets before the exclusive window end, allowing for clock roundoff."""
    horizon = (end - origin) / step
    if not isfinite(horizon):
        raise ModelDefinitionError(f"{label}: series horizon is not finite")
    if horizon <= 1:
        return 1
    buckets = floor(horizon)
    if horizon == buckets:
        return buckets
    # Match reached() in native/inputs.c when the end is just past an edge.
    edge = origin + buckets * step
    scale = max(abs(origin), abs(edge))
    tolerance = min(1e-6 * step, (8 + 0.5 * buckets) * float_info.epsilon * scale)
    return buckets if end - edge <= tolerance else buckets + 1


class InputField:
    """Requirements of a slot at its actual path in a selected tree."""

    def __init__(self, instance: Instance, field: Field, window: Window,
                 panels: dict[Scenario, tuple[str, int]]):
        self.key = instance.model, field.name
        self.label = f"{instance.label}.{field.name}"
        value = instance.values[field.name]
        self.varied = any(_axes(value))
        self.is_series = field.kind == "series"
        self.sequential = field.kind == "input"
        self.required = field.size
        if self.is_series and isfinite(window.duration):
            assert field.step is not None
            end = window.warmup + window.duration + window.cooldown
            self.required = _series_length(end, field.origin, field.step, self.label)
        # All members need the same stream and length. Use the first bound
        # field's path and the largest inferred horizon for the whole panel.
        self._panels = panels
        for source in options(value):
            if isinstance(source, ScenarioSource) and source.scenario.columns:
                plan = source.scenario
                tag, length = panels.get(plan, (plan.tag or self.label, 0))
                panels[plan] = tag, max(length, self.required or 0)
        self._specs: dict[int, InputSpec] = {}

    def column(self, design: Design) -> InputColumn:
        points = design.points if self.varied else design.points[:1]
        specs = tuple(self._resolve(point.bindings[self.key]) for point in points)
        return InputColumn(self.key, self.label, specs)

    def _row_request(self, source: RowSource) -> RowRequest:
        tag = source.tag if source.tag is not None else self.label
        if isinstance(source, ScenarioSource):
            plan = source.scenario
            if plan.length_hint is None and self.required is None:
                raise ModelDefinitionError(
                    f"{self.label}: generated inputs need length for sequences or unbounded windows")
            tag, horizon = self._panels.get(plan, (tag, self.required or 0))
            length = plan.length_hint or horizon
            if plan.max_length is not None and length > plan.max_length:
                raise ModelDefinitionError(f"{self.label}: inferred length exceeds max_length")
            return RowRequest(plan, tag, int(length))

        validate_tag(source.tag)
        validate_length("max_length", source.max_length)
        validate_length("length_hint", source.length_hint)
        if not callable(source.generate) or not isinstance(source.prefix_stable, bool):
            raise ModelDefinitionError(f"{self.label}: invalid RowSource")
        validate_policy(source.on_exhausted, extend=source.prefix_stable)
        # A wrap period or length-dependent sampler must keep its original size.
        length = source.length_hint or self.required or 1024
        if source.on_exhausted == "extend" and self.required is not None:
            length = max(self.required, length)
        elif source.length_hint is None and (not source.prefix_stable
                                              or source.on_exhausted == "wrap"):
            length = max(length, 1024)
        if source.max_length is not None:
            length = min(length, source.max_length)
        return RowRequest(source, tag, int(length))

    def _resolve(self, source: Source) -> InputSpec:
        existing = self._specs.get(id(source))
        if existing is not None:
            return existing
        if not isinstance(source.on_exhausted, str) or source.on_exhausted not in POLICIES:
            raise ModelDefinitionError(f"{self.label}: invalid exhaustion policy")
        policy = POLICIES[source.on_exhausted]
        if isinstance(source, _PREDICTED):
            if not self.sequential:
                raise ModelDefinitionError(f"{self.label}: predicted sources require cb.Input")
            if isinstance(source, PredictionTrace):
                source.verify()
            spec = InputSpec(source, policy)
        elif isinstance(source, DistributionSource):
            spec = distribution_spec(source, self.label)
        elif isinstance(source, (GeneratedRows, ScenarioSource, RowSource)):
            request = self._row_request(source)
            member = source.column if isinstance(source, ScenarioSource) else 0
            spec = InputSpec(source, policy, request, stream=request.tag, member=member)
        elif isinstance(source, (TraceSource, EmptySource)):
            if isinstance(source, TraceSource):
                source.verify()
            if (self.is_series and isinstance(source, TraceSource) and not source.partial
                    and source.on_exhausted == "fail" and self.required is not None
                    and len(source.values) < self.required):
                raise ModelDefinitionError(
                    f"{self.label}: trace has {len(source.values)} rows, needs {self.required}")
            spec = InputSpec(source, policy)
        else:
            raise ModelDefinitionError(f"{self.label}: unsupported input source")
        self._specs[id(source)] = spec
        return spec
