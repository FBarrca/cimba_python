"""Plan static records, relative references and point-dependent column writes."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from cimba.compiler import ensure
from cimba.engine.abi import SOLVER_STATE, TRIAL_HEADER
from cimba.layout import TrialImageLayout, array_dtype
from cimba.modeling import Array, Decision, Sweep
from cimba.schema import INPUT_KINDS, Assembly

from .descriptors import Descriptors, descriptors, observations
from .design import Design, Key
from .inputs import InputColumn, InputField
from .rows import RowSchedule
from .settings import Window

if TYPE_CHECKING:
    from cimba.engine.highs import Problem


@dataclass(frozen=True, eq=False)
class ArrayValue:
    length: int
    values: np.ndarray | None

    @classmethod
    def of(cls, array: Array, dtype: np.dtype) -> ArrayValue:
        elements = None
        if array.values is not None and array.length:
            elements = np.asarray(array.values, dtype=dtype)
            elements.flags.writeable = False
        return cls(array.length, elements)


@dataclass(frozen=True, eq=False)
class ArrayColumn:
    key: Key
    offset: int
    options: tuple[ArrayValue, ...]


@dataclass(frozen=True, eq=False)
class Columns:
    """Only varied scalars and arrays and input choices depend on the design."""

    points: int
    scalars: tuple[tuple[Key, np.ndarray], ...]
    arrays: tuple[ArrayColumn, ...]
    inputs: tuple[InputColumn, ...]
    schedule: RowSchedule


@dataclass(frozen=True, eq=False)
class PreparedTree:
    # Dispatch and callback addresses in the image and tables borrow this code.
    compiled: MappingProxyType
    capturing: Descriptors
    quiet: Descriptors
    prefix: np.ndarray
    references: tuple[tuple[Key, int], ...]
    collections: tuple[tuple[Key, np.ndarray], ...]
    solvers: tuple[tuple[int, np.ndarray], ...]   # initial cpy_solver_state by offset
    problems: tuple[Problem, ...]                 # one native problem may serve many fields


def _solver_state(solver) -> np.ndarray:
    state = np.zeros(SOLVER_STATE.itemsize + solver.initial.nbytes, dtype=np.uint8)
    header = np.ndarray((), dtype=SOLVER_STATE, buffer=state)
    header["solver"] = solver.native.address
    header["objective"] = np.nan
    state[SOLVER_STATE.itemsize:] = solver.initial.view(np.uint8)
    state.flags.writeable = False
    return state


class TrialPlan:
    def __init__(self, assembly: Assembly, window: Window):
        self.layout = TrialImageLayout.of(assembly)
        self.window = window
        self.observed = observations(assembly)
        self.inputs: list[InputField] = []
        panels = {}
        self.outputs: list[Key] = []
        self._scalars: dict[Key, np.dtype] = {}
        self._arrays: dict[Key, tuple[np.dtype, tuple[ArrayValue, ...]]] = {}
        for instance in assembly.instances:
            record = self.layout.by_object[instance.model].record
            for field in instance.schema.fields:
                key = instance.model, field.name
                value = instance.values[field.name]
                if field.kind in {"param", "field", "output"}:
                    if field.kind == "output":
                        self.outputs.append(key)
                    if isinstance(value, (Sweep, Decision)):
                        self._scalars[key] = record.dtype[field.name]
                elif field.kind == "array":
                    dtype = array_dtype(field.value_type)
                    fixed = () if isinstance(value, Sweep) else (ArrayValue.of(value, dtype),)
                    self._arrays[key] = dtype, fixed
                elif field.kind in INPUT_KINDS:
                    self.inputs.append(InputField(instance, field, window, panels))

    def columns(self, design: Design) -> Columns:
        inputs = tuple(slot.column(design) for slot in self.inputs)
        scalars = []
        for key, dtype in self._scalars.items():
            values = np.asarray([p.bindings[key] for p in design.points], dtype=dtype)
            values.flags.writeable = False
            scalars.append((key, values))
        arrays = tuple(
            ArrayColumn(key, self.layout.arrays[key],
                        fixed or tuple(ArrayValue.of(p.bindings[key], dtype)
                                       for p in design.points))
            for key, (dtype, fixed) in self._arrays.items())
        points = len(design.points)
        return Columns(points, tuple(scalars), arrays, inputs, RowSchedule(inputs, points))

    def _address(self, target: Any) -> int:
        """Block-relative location of a model or an entity handle in its owner."""
        owner = self.layout.assembly.entities.get(target)
        if owner is None:
            return self.layout.by_object[target].offset
        model, name = owner
        placement = self.layout.by_object[model]
        return placement.offset + placement.record.offset(name)

    def prepare(self) -> PreparedTree:
        instances = self.layout.assembly.instances
        schemas = {instance.schema.cls: instance.schema for instance in instances}
        compiled = MappingProxyType({cls: ensure(schema) for cls, schema in schemas.items()})
        tables = descriptors(self.layout, compiled, self.observed)

        # One read-only image of the header and records, independent of trial
        # count and array lengths. It contains no pointers into a trial block.
        size = min((*self.layout.arrays.values(), *self.layout.solvers.values()),
                   default=self.layout.size)
        prefix = np.zeros(size, dtype=np.uint8)
        header = np.ndarray((), dtype=TRIAL_HEADER, buffer=prefix)
        header["warmup"] = self.window.warmup
        header["duration"] = self.window.duration
        header["cooldown"] = self.window.cooldown
        references = []
        collections = []
        solvers = []
        problems: dict[Problem, None] = {}
        binding = 0
        for instance in instances:
            placement = self.layout.by_object[instance.model]
            record = np.ndarray((), dtype=placement.record.dtype, buffer=prefix,
                                offset=placement.offset)
            record["class_descriptor"] = compiled[instance.schema.cls].dispatch.ctypes.data
            for field in instance.schema.fields:
                name = field.name
                key = instance.model, name
                value: Any = instance.values[name]
                if field.kind in {"param", "field", "output"} and key not in self._scalars:
                    if value is None:
                        value = np.nan if field.value_type is float else 0
                    record[name] = value
                elif field.kind in {"child", "ref"} and value is not None:
                    references.append((key, self._address(value)))
                elif field.kind == "array":
                    references.append((key, self.layout.arrays[key]))
                elif field.kind == "solver":
                    assert value is not None
                    references.append((key, self.layout.solvers[key]))
                    solvers.append((self.layout.solvers[key], _solver_state(value)))
                    problems[value.native] = None
                elif field.kind == "collection":
                    assert isinstance(value, tuple)
                    offsets = np.asarray([self._address(child) if child is not None else 0
                                          for child in value], dtype=np.uintp)
                    offsets.flags.writeable = False
                    collections.append((key, offsets))
                    record[f"{name}_length"] = len(value)
                elif field.kind in INPUT_KINDS:
                    slot = record[name]
                    slot["step"] = field.step or 0.0
                    slot["origin"] = field.origin
                    slot["available_after"] = field.available_after
                    slot["indexed_size"] = field.size or 0
                    slot["binding"] = binding
                    binding += 1
        prefix.flags.writeable = False
        return PreparedTree(compiled, tables, tables.without_captures(), prefix,
                            tuple(references), tuple(collections), tuple(solvers), tuple(problems))
