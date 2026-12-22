"""Physical record and trial-image plans derived from logical assemblies."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Any, get_args, get_origin

import numpy as np

from cimba.engine.abi import INPUT_SLOT, POINTER, SOLVER_STATE, TRIAL_HEADER
from cimba.modeling import (
    Condition, Container, Dataset, FractionalContainer, Model, PriorityStore, Resource, Store,
    options,
)
from cimba.schema import INPUT_KINDS, Assembly, ClassSchema, is_int_enum


def _scalar_dtype(annotation: Any) -> Any:
    if annotation is int or is_int_enum(annotation):
        # An IntEnum field holds its member's integer value.
        return np.int64
    if annotation is bool:
        return np.bool_
    if annotation is float:
        return np.float64
    raise TypeError(f"native records support scalar float, int, bool and IntEnum, got {annotation!r}")


# A dtype title identifies an entity even when an unrelated NumPy record
# has a single pointer-sized field with exactly the same name.
HANDLE_TITLE = "__cimba_entity"


def _handle(name: str, title: str = HANDLE_TITLE) -> np.dtype:
    return np.dtype([((title, name), POINTER)], align=True)


CONTAINER_HANDLE = _handle("container_handle")
FRACTIONAL_HANDLE = _handle("fractional_handle")
RESOURCE_HANDLE = _handle("resource_handle")
DATASET_HANDLE = _handle("dataset_handle")
CONDITION_HANDLE = _handle("condition_handle")
STORE_INT_HANDLE = _handle("store_int_handle")
STORE_FLOAT_HANDLE = _handle("store_float_handle")
PRIORITY_INT_HANDLE = _handle("priority_int_handle")
PRIORITY_FLOAT_HANDLE = _handle("priority_float_handle")
# Entity kind of each handle member, for compile errors about entity references
HANDLE_ENTITIES = {
    "container_handle": "Container", "fractional_handle": "FractionalContainer",
    "resource_handle": "Resource", "dataset_handle": "Dataset",
    "condition_handle": "Condition", "store_int_handle": "Store[int]",
    "store_float_handle": "Store[float]", "priority_int_handle": "PriorityStore[int]",
    "priority_float_handle": "PriorityStore[float]", "store_model_handle": "Store",
    "priority_model_handle": "PriorityStore",
}
STORE_MODEL_TARGETS: dict[str, type[Model]] = {}
MODEL_RECORD_CLASSES: dict[str, type[Model]] = {}


def _model_store_handle(model_class: type[Model], priority: bool) -> np.dtype:
    marker = f"__cimba_store_target_{id(model_class):x}"
    STORE_MODEL_TARGETS[marker] = model_class
    name = "priority_model_handle" if priority else "store_model_handle"
    return _handle(name, marker)


def entity_handle(annotation: Any, where: str) -> Any:
    """The record member that holds an entity's native handle.

    A ``Ref`` to an entity points at this member in the owning record, so
    compiled code reads a referenced entity as the entity itself.
    """
    if annotation is Container:
        return CONTAINER_HANDLE
    if annotation is FractionalContainer:
        return FRACTIONAL_HANDLE
    if annotation is Resource:
        return RESOURCE_HANDLE
    if annotation is Dataset:
        return DATASET_HANDLE
    if annotation is Condition:
        return CONDITION_HANDLE
    if get_origin(annotation) in (Store, PriorityStore):
        entity_type = get_origin(annotation)
        arguments = get_args(annotation)
        if len(arguments) != 1 or not (
            arguments[0] in (int, float) or
            isinstance(arguments[0], type) and issubclass(arguments[0], Model)
        ):
            raise TypeError(f"{where}: Store value type must be int, float or Model")
        if arguments[0] in (int, float):
            return {
                (Store, int): STORE_INT_HANDLE,
                (Store, float): STORE_FLOAT_HANDLE,
                (PriorityStore, int): PRIORITY_INT_HANDLE,
                (PriorityStore, float): PRIORITY_FLOAT_HANDLE,
            }[(entity_type, arguments[0])]
        model_class = arguments[0]
        assert isinstance(model_class, type) and issubclass(model_class, Model)
        return _model_store_handle(model_class, entity_type is PriorityStore)
    return POINTER


@dataclass(frozen=True)
class RecordLayout:
    schema: ClassSchema
    dtype: np.dtype

    @classmethod
    @lru_cache(maxsize=512)
    def of(cls, schema: ClassSchema) -> "RecordLayout":
        # The title is a zero-cost type tag: distinct model classes can have
        # identical field shapes while requiring different child view types.
        marker = f"__cimba_class_{id(schema.cls):x}"
        MODEL_RECORD_CLASSES[marker] = schema.cls
        members: list[tuple] = [((marker, "class_descriptor"), POINTER)]
        for field in schema.fields:
            if field.kind in {"param", "field", "output"}:
                members.append((field.name, _scalar_dtype(field.value_type)))
            elif field.kind in INPUT_KINDS:
                members.append((field.name, INPUT_SLOT))
            elif field.kind == "collection":
                members.append((field.name, POINTER))
                members.append((f"{field.name}_length", np.uint64))
            elif field.kind == "array":
                # The record holds the element buffer's address and length;
                # the buffer itself is per instance (see TrialImageLayout and
                # cpy_model_array). A released spawned model's length is -1.
                members.append((field.name, POINTER))
                members.append((f"{field.name}_length", np.int64))
            elif field.kind == "entity":
                members.append((field.name, entity_handle(
                    field.value_type, f"{schema.cls.__name__}.{field.name}")))
            else:
                members.append((field.name, POINTER))
        record = cls(schema, np.dtype(members, align=True))
        # Base-typed views load fields by the base's offsets and scalar types.
        # Reject redeclarations or multiple inheritance that would break that
        # contract rather than silently reading the wrong bytes.
        fields = record.dtype.fields
        assert fields is not None
        for base in schema.cls.__mro__[1:]:
            if not issubclass(base, Model) or base is Model:
                continue
            inherited = cls.of(ClassSchema.of(base)).dtype
            assert inherited.names is not None and inherited.fields is not None
            for name in inherited.names[1:]:
                if fields[name][:2] != inherited.fields[name][:2]:  # pyright: ignore[reportArgumentType]
                    raise TypeError(f"{schema.cls.__name__}.{name}: native layout "
                                    f"must preserve the field declared by {base.__name__}")
        return record

    def offset(self, field_name: str) -> int:
        fields = self.dtype.fields
        assert fields is not None
        return fields[field_name][1]  # pyright: ignore[reportArgumentType]


@dataclass(frozen=True)
class Placement:
    model: Any
    label: str
    offset: int
    record: RecordLayout


def array_dtype(element) -> np.dtype:
    """Element storage of a ``cb.Array[element]``, as compiled code reads it."""
    return np.dtype({int: np.int64, float: np.float64, bool: np.bool_}[element])


@dataclass(frozen=True)
class TrialImageLayout:
    """Records of every static instance, then their arrays and solver states.

    A static array's elements live in the trial image after the records, so
    each trial gets its own copy with the block and nothing is allocated or
    freed natively. Its space fits the longest option of a swept length.
    """

    assembly: Assembly
    placements: tuple[Placement, ...]
    by_object: MappingProxyType
    size: int
    arrays: MappingProxyType   # (model, field) -> offset of the elements
    solvers: MappingProxyType  # (model, field) -> offset of the cpy_solver_state

    @classmethod
    def of(cls, assembly: Assembly) -> "TrialImageLayout":
        offset = TRIAL_HEADER.itemsize
        placements: list[Placement] = []
        index: dict[Any, Placement] = {}
        for instance in assembly.instances:
            record = RecordLayout.of(instance.schema)
            alignment = record.dtype.alignment
            offset = (offset + alignment - 1) // alignment * alignment
            placement = Placement(instance.model, instance.label, offset, record)
            placements.append(placement)
            index[instance.model] = placement
            offset += record.dtype.itemsize
        arrays: dict[tuple[Any, str], int] = {}
        for instance in assembly.instances:
            for field in instance.schema.fields:
                if field.kind != "array":
                    continue
                value = instance.values[field.name]
                length = max((len(choice) for choice in options(value)
                              if choice is not None), default=0)
                offset = (offset + 7) // 8 * 8
                arrays[(instance.model, field.name)] = offset
                offset += length * array_dtype(field.value_type).itemsize
        if arrays:
            offset = (offset + 7) // 8 * 8
        solvers: dict[tuple[Any, str], int] = {}
        for instance in assembly.instances:
            for field in instance.schema.fields:
                if field.kind == "solver":
                    offset = (offset + 7) // 8 * 8
                    solvers[(instance.model, field.name)] = offset
                    offset += (SOLVER_STATE.itemsize +
                               instance.values[field.name].initial.nbytes)
        return cls(assembly, tuple(placements), MappingProxyType(index), offset,
                   MappingProxyType(arrays), MappingProxyType(solvers))
