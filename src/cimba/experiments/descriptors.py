"""Build and retain the read-only native tables for a selected model tree."""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field, replace
from hashlib import sha256
from math import inf
from typing import get_origin

import numpy as np

from cimba.engine.abi import (
    ENTITY_DESCRIPTOR, HOOK_DESCRIPTOR, INPUT_DESCRIPTOR, OBSERVATION_DESCRIPTOR,
    PROCESS_DESCRIPTOR, TRIAL_DESCRIPTOR, EntityKind,
)
from cimba.layout import TrialImageLayout
from cimba.modeling import (
    FRACTIONAL_UNLIMITED, Condition, Container, Dataset, FractionalContainer,
    PriorityStore, Resource, Store, fractional_quanta,
)
from cimba.schema import INPUT_KINDS, Assembly, Field, Instance, ModelDefinitionError

from .design import Key
from .settings import ExperimentConfigError


def _native_name(label: str, limit: int = 31) -> bytes:
    encoded = label.encode("utf-8")
    if len(encoded) <= limit:
        return encoded
    suffix = sha256(encoded).hexdigest()[:8].encode()
    return encoded[:limit - 9] + b"-" + suffix


def observations(assembly: Assembly) -> np.ndarray:
    """Validate the observation graph before compiling or running any trial."""
    indices: dict[int, int] = {}
    conditions = []
    position = 0
    for instance in assembly.instances:
        for field in instance.schema.fields:
            if field.kind != "entity":
                continue
            entity = instance.values[field.name]
            indices.setdefault(id(entity), position)
            if isinstance(entity, Condition):
                conditions.append((position, entity, f"{instance.label}.{field.name}"))
            position += 1
    pairs = []
    for index, condition, label in conditions:
        for subject in condition.observed:
            target = indices.get(id(subject))
            if target is None:
                raise ModelDefinitionError(
                    f"{label}: observes a {type(subject).__name__} that is not an "
                    "entity of this model tree (observe the entities your models "
                    "hold, after assigning them)")
            pairs.append((index, target))
    table = np.array(pairs, dtype=OBSERVATION_DESCRIPTOR)
    table.flags.writeable = False
    return table


def _entity(instance: Instance, field: Field):
    label = f"{instance.label}.{field.name}"
    entity = instance.values[field.name]
    initial, scale = 0, 0.0
    if field.value_type is Container:
        kind, capacity = EntityKind.CONTAINER, 1_000_000_000
        initial = entity.initial
    elif field.value_type is FractionalContainer:
        kind, scale = EntityKind.FRACTIONAL, float(10 ** entity.decimals)
        initial = fractional_quanta(entity.initial, entity.decimals)
        capacity = (FRACTIONAL_UNLIMITED if entity.capacity == inf
                    else fractional_quanta(entity.capacity, entity.decimals))
        if not 0 < capacity or initial > capacity:
            raise ExperimentConfigError(
                f"{label}: capacity must be positive and at least initial")
    elif field.value_type is Resource:
        kind, capacity = EntityKind.RESOURCE, entity.initial_capacity
    elif field.value_type is Dataset:
        kind, capacity = EntityKind.DATASET, 0
    elif get_origin(field.value_type) is Store:
        kind, capacity = EntityKind.STORE, entity.capacity
    elif get_origin(field.value_type) is PriorityStore:
        kind, capacity = EntityKind.PRIORITY_STORE, entity.capacity
    elif field.value_type is Condition:
        kind, capacity = EntityKind.CONDITION, 0
    else:
        raise ExperimentConfigError(f"{label}: native handle not implemented")
    return kind, int(entity.captured), capacity, initial, scale, _native_name(label)


@dataclass(frozen=True, eq=False)
class Descriptors:
    entities: np.ndarray
    processes: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    inputs: np.ndarray
    observations: np.ndarray
    captures: tuple[tuple[int, Key], ...]
    descriptor: np.ndarray = dataclass_field(init=False)
    queues: tuple[int, ...] = dataclass_field(init=False)

    def __post_init__(self):
        header = np.zeros(1, dtype=TRIAL_DESCRIPTOR)
        for name, count in (("entities", "entity_count"), ("processes", "process_count"),
                            ("starts", "start_count"), ("ends", "end_count"),
                            ("inputs", "input_count"), ("observations", "observation_count")):
            table = getattr(self, name)
            table.flags.writeable = False
            header[name] = table.ctypes.data
            header[count] = len(table)
        header.flags.writeable = False
        queues = tuple(i for i, _ in self.captures
                       if self.entities["kind"][i] in (EntityKind.STORE, EntityKind.PRIORITY_STORE))
        object.__setattr__(self, "descriptor", header)
        object.__setattr__(self, "queues", queues)

    @property
    def capture_indices(self) -> tuple[int, ...]:
        return tuple(index for index, _ in self.captures)

    def reserve_queues(self, counts: dict[int, int]) -> Descriptors:
        """Create a new immutable entity table only if the sizing hint changed."""
        if all(self.entities["history_reserve"][i] == n for i, n in counts.items()):
            return self
        entities = self.entities.copy()
        for i, n in counts.items():
            entities["history_reserve"][i] = n
        return replace(self, entities=entities)

    def without_captures(self) -> Descriptors:
        if not self.captures:
            return self
        entities = self.entities.copy()
        entities["reserved"] = 0
        return replace(self, entities=entities, captures=())


def descriptors(layout: TrialImageLayout, compiled, observed: np.ndarray) -> Descriptors:
    """Take entity settings once. The capture mask also determines result fields."""
    entities, processes, inputs, starts, ends, captures = [], [], [], [], [], []
    for instance in layout.assembly.instances:
        placement = layout.by_object[instance.model]
        code = compiled[instance.schema.cls]
        for field in instance.schema.fields:
            if field.kind == "entity":
                offset = placement.record.offset(field.name)
                entity = _entity(instance, field)
                if entity[1]:
                    captures.append((len(entities), (instance.model, field.name)))
                entities.append((placement.offset, offset, *entity))
            elif field.kind in INPUT_KINDS:
                label = f"{instance.label}.{field.name}"
                inputs.append((placement.offset, placement.record.offset(field.name),
                               label.encode("utf-8")[:95]))
        for name, copies, priority in instance.schema.processes:
            processes.append((placement.offset, code.entries[name],
                              priority, copies, _native_name(name)))
    for instance in reversed(layout.assembly.instances):
        placement = layout.by_object[instance.model]
        code = compiled[instance.schema.cls]
        starts.extend((placement.offset, code.entries[name]) for name in instance.schema.starts)
        ends.extend((placement.offset, code.entries[name]) for name in instance.schema.ends)
    return Descriptors(
        np.array(entities, dtype=ENTITY_DESCRIPTOR),
        np.array(processes, dtype=PROCESS_DESCRIPTOR),
        np.array(starts, dtype=HOOK_DESCRIPTOR),
        np.array(ends, dtype=HOOK_DESCRIPTOR),
        np.array(inputs, dtype=INPUT_DESCRIPTOR),
        observed, tuple(captures),
    )
