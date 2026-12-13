"""Immutable, source-agnostic descriptions of simulation inputs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from numbers import Integral
from struct import unpack
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cimba.modeling import IndexedInput, Input, Series


# Per-row safety bound for automatic extension, overridden with max_length.
DEFAULT_MAX_LENGTH = 1 << 20


class InputError(ValueError):
    """An input cannot be bound or generated as requested."""


def validate_tag(tag: str | None) -> None:
    if tag is not None and not isinstance(tag, str):
        raise InputError("tag must be a string or None")
    if tag is not None and not tag.strip():
        raise InputError("tag must not be empty")


def validate_length(name: str, length: int | None, *, optional: bool = True) -> None:
    if length is None and optional:
        return
    if (isinstance(length, bool) or not isinstance(length, Integral)
            or not 1 <= length <= np.iinfo(np.intp).max // 8):
        raise InputError(f"{name} must be a positive, addressable integer")


def numeric_array(values, shape: tuple[int, ...], method: str) -> NDArray[np.float64]:
    """Validate shape and numeric type before converting a provider response."""
    try:
        raw = np.asarray(values)
        if raw.shape != shape or raw.dtype.kind not in "biuf":
            raise InputError(
                f"{method}: generator returned invalid rows, expected numeric {shape}, "
                f"got {raw.dtype} {raw.shape}")
        return np.asarray(raw, dtype=np.float64)
    except InputError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"{method}: generator returned invalid rows, expected {shape}") from exc


def checked_array(values, shape: tuple[int, ...], method: str) -> NDArray[np.float64]:
    """Validate a whole response before exposing its data to native code."""
    result = numeric_array(values, shape, method)
    if not np.isfinite(result).all():
        raise InputError(f"{method}: generator returned invalid rows with non-finite values")
    return result


def reference(data: ArrayLike, name: str = "source") -> tuple[NDArray[np.float64], str]:
    """Copy and fingerprint a finite, one-dimensional reference series."""
    message = f"{name}: expected a non-empty, finite 1-D series of real numbers"
    try:
        raw = np.asarray(data)
    except (ValueError, TypeError, OverflowError) as exc:
        raise InputError(message) from exc
    if raw.ndim != 1 or raw.size == 0 or raw.dtype.kind not in "biuf":
        raise InputError(message)
    values = np.array(raw, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(values).all():
        raise InputError(message)
    values.flags.writeable = False
    return values, sha256(values.data).hexdigest()


@runtime_checkable
class Source(Protocol):
    @property
    def on_exhausted(self) -> str: ...

    def describe(self) -> dict[str, Any]: ...


@dataclass(frozen=True, eq=False)
class EmptySource(Input[Any]):
    """The finite, empty binding of an unbound optional Input field."""

    on_exhausted: str = "fail"

    def describe(self) -> dict[str, Any]:
        return {"version": 1, "method": "empty", "length": 0,
                "on_exhausted": self.on_exhausted}


@runtime_checkable
class RowSource(Source, Protocol):
    @property
    def prefix_stable(self) -> bool: ...

    @property
    def max_length(self) -> int | None: ...

    @property
    def length_hint(self) -> int | None: ...

    @property
    def tag(self) -> str | None: ...

    def generate(
        self, rngs: Sequence[np.random.Generator], length: int
    ) -> NDArray[np.float64]: ...


def validate_policy(policy: str, *, extend: bool = False) -> str:
    choices = {"fail", "wrap", "end_trial"}
    if extend:
        choices.add("extend")
    if not isinstance(policy, str) or policy not in choices:
        raise InputError(f"on_exhausted must be one of {sorted(choices)}")
    return policy


@dataclass(frozen=True, eq=False)
class TraceSource(Input[Any], Series[Any], IndexedInput[Any]):
    values: NDArray[np.float64]
    fingerprint: str
    on_exhausted: str = "fail"
    # A realized prefix can be shorter than a window with sparse access.
    partial: bool = False

    def __post_init__(self) -> None:
        validate_policy(self.on_exhausted)
        if (not isinstance(self.values, np.ndarray) or self.values.dtype != np.float64
                or self.values.ndim != 1 or not self.values.flags.c_contiguous
                or not self.values.flags.aligned or not np.isfinite(self.values).all()):
            raise InputError("trace: expected a contiguous, finite 1-D float64 array")
        if self.partial and self.on_exhausted != "fail":
            raise InputError("a realized prefix must fail on exhaustion")
        if not self.partial and not self.values.size:
            raise InputError("trace: expected a non-empty reference")
        self.values.flags.writeable = False

    def describe(self) -> dict[str, Any]:
        return {
            "version": 1, "method": "trace", "length": len(self.values),
            "sha256": self.fingerprint, "on_exhausted": self.on_exhausted,
            **({"partial": True} if self.partial else {}),
        }

    def verify(self) -> None:
        if sha256(self.values.data).hexdigest() != self.fingerprint:
            raise InputError("trace reference data changed after construction")


def trace(data: ArrayLike, *, on_exhausted: str = "fail") -> TraceSource:
    """Replay the same precomputed observations from the start in every replication.

    Use generated() for replication-specific paths.
    """
    values, fingerprint = reference(data, "trace")
    return TraceSource(values, fingerprint, on_exhausted)


@dataclass(frozen=True, eq=False)
class DistributionSource(Input[Any], Series[Any], IndexedInput[Any]):
    method: str
    parameters: tuple[tuple[str, Any], ...]
    on_exhausted: str = "fail"
    tag: str | None = None

    def __post_init__(self) -> None:
        validate_tag(self.tag)
        if self.on_exhausted != "fail":
            raise InputError("native distributions have no exhaustion policy")

    def describe(self) -> dict[str, Any]:
        return {"version": 1, "method": f"dist.{self.method}",
                "parameters": dict(self.parameters), "tag": self.tag}


@dataclass(frozen=True, eq=False)
class GeneratedRows(Input[Any], Series[Any], IndexedInput[Any]):
    """A finite row source whose generator consumes RNG draws in prefix order."""

    method: str
    data: NDArray[np.float64]
    fingerprint: str
    parameters: tuple[tuple[str, Any], ...]
    draw: Callable[[np.random.Generator, int], NDArray[np.float64]] = field(repr=False)
    tag: str | None = None
    prefix_stable: bool = True
    max_length: int | None = None
    length_hint: int | None = None
    on_exhausted: str = "extend"

    def __post_init__(self) -> None:
        validate_tag(self.tag)
        if not callable(self.draw) or not isinstance(self.prefix_stable, bool):
            raise InputError("row_source requires a callable draw and boolean prefix_stable")
        validate_length("max_length", self.max_length)
        validate_length("length_hint", self.length_hint)
        validate_policy(self.on_exhausted, extend=self.prefix_stable)

    def generate(
        self, rngs: Sequence[np.random.Generator], length: int
    ) -> NDArray[np.float64]:
        self._validate_request(length)
        rows = np.empty((len(rngs), length), dtype=np.float64)
        for i, rng in enumerate(rngs):
            rows[i] = self._checked_row(self.draw(rng, length), length, i)
        rows.flags.writeable = False
        return rows

    def _validate_request(self, length: int) -> None:
        validate_length("length", length, optional=False)
        if self.max_length is not None and length > self.max_length:
            raise InputError(f"{self.method}: invalid row length {length}")
        if sha256(self.data.data).hexdigest() != self.fingerprint:
            raise InputError(f"{self.method}: reference data changed after construction")

    def _checked_row(self, values, length: int, index: int) -> NDArray[np.float64]:
        return checked_array(values, (length,), f"{self.method} row {index}")

    def describe(self) -> dict[str, Any]:
        return {
            "version": 1, "method": self.method,
            "parameters": dict(self.parameters), "sha256": self.fingerprint,
            "tag": self.tag, "prefix_stable": self.prefix_stable,
            "max_length": self.max_length, "on_exhausted": self.on_exhausted,
        }


def row_source(
    method: str, data: ArrayLike,
    draw: Callable[[np.random.Generator, int], NDArray[np.float64]],
    *, parameters: dict[str, Any] | None = None, tag: str | None = None,
    prefix_stable: bool = True, max_length: int | None = None,
    length_hint: int | None = None, on_exhausted: str = "extend",
) -> GeneratedRows:
    values, fingerprint = reference(data, method)
    return GeneratedRows(method, values, fingerprint,
                         tuple(sorted((parameters or {}).items())), draw,
                         tag, prefix_stable, max_length, length_hint,
                         on_exhausted)


@lru_cache(maxsize=1024)
def _tag_words(tag: str) -> tuple[int, ...]:
    # Cache only the immutable stream identity. Each seed gets its own RNG.
    return unpack("<4I", sha256(tag.encode("utf-8")).digest()[:16])


def trace_rng(seed: int, tag: str) -> np.random.Generator:
    """Derive a stable stream without consuming another input's RNG."""
    if tag is None:
        raise InputError("trace_rng requires a stream tag")
    validate_tag(tag)
    value = int(seed)
    return np.random.default_rng((value & 0xffffffff, (value >> 32) & 0xffffffff,
                                  *_tag_words(tag)))
