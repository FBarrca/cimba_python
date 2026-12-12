"""Configure experiments and select original trial coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cimba.inputs.sources import Source
from cimba.modeling import Model, Sweep
from cimba.results import Results
from cimba.schema import STRUCTURAL, Assembly, ModelDefinitionError
from .design import Design, DesignPoint, seed_grid, trial_seed
from .execution import Group
from .settings import ExperimentConfigError, TrialsFailed as TrialsFailed, Window
from .snapshot import Snapshot


@dataclass(frozen=True)
class _SeedPlan:
    seed: int
    seeding: str
    points: int
    replications: int

    def full(self) -> np.ndarray:
        """One vector for common seeds or one row per independent point."""
        values = seed_grid(self.seed, self.replications, points=self.points,
                           seeding=self.seeding)
        values.flags.writeable = False
        return values

    def selected(self, indices: tuple[int, ...]) -> np.ndarray:
        """A focused first call only needs the selected coordinates."""
        derived = {}
        seeds = np.empty((len(indices), 1), dtype=np.uint64)
        for i, index in enumerate(indices):
            point, rep = divmod(index, self.replications)
            if self.seeding == "common":
                point = 0
            key = point, rep
            if key not in derived:
                derived[key] = trial_seed(self.seed, rep, point, seeding=self.seeding)
            seeds[i, 0] = derived[key]
        return seeds


class Experiment:
    def __init__(self, model: Model, *, replications: int = 1,
                 window: Window | None = None, seed: int = 0,
                 seeding: str = "common", seeds: np.ndarray | None = None):
        if replications < 1:
            raise ExperimentConfigError("replications must be positive")
        if seeding not in {"common", "independent"}:
            raise ExperimentConfigError("seeding must be common or independent")
        self.model = model
        self.replications = int(replications)
        self.window = window or Window()
        self.seed = int(seed)
        self.seeding = seeding
        self._configure(Assembly.of(model), seeds)

    @classmethod
    def _from_assembly(cls, assembly: Assembly, *, replications: int, window: Window,
                       seed: int) -> Experiment:
        """Reproduce a saved optimizer candidate without installing it on live objects."""
        experiment = cls.__new__(cls)
        experiment.model = assembly.root
        experiment.replications = replications
        experiment.window = window
        experiment.seed = seed
        experiment.seeding = "common"
        experiment._configure(assembly, None)
        return experiment

    def _configure(self, assembly: Assembly, seeds: np.ndarray | None) -> None:
        # The full tree includes every option of a swept child, reference or
        # collection; it is used for design expansion. Trials run on per-option
        # trees, each built and validated here, before any trial runs.
        self.assembly = assembly
        self.design = Design.of(self.assembly)
        self._swept_structure = tuple(
            (instance.model, field.name)
            for instance in self.assembly.instances for field in instance.schema.fields
            if field.kind in STRUCTURAL and isinstance(instance.values[field.name], Sweep))
        self._variants = self._build_variants()
        # With structural sweeps this lays out every option; runs then use one
        # layout per selected combination.
        self.seeds = None if seeds is None else np.asarray(seeds, dtype=np.uint64).copy()
        self._derived: tuple[_SeedPlan, np.ndarray] | None = None
        if self.seeds is not None and self.seeds.shape not in {
            (self.replications,), (len(self.design.points), self.replications)
        }:
            raise ExperimentConfigError("seeds must have one per replication or trial")
        self.snapshot = Snapshot(self.assembly, self.window)
        self.layout = self.snapshot.layout
        if self._variants:
            # Validate sources even when their option is never selected.
            self.snapshot.validate(self.design)
        self._groups = self._groups_for(self.design)

    def _variant_key(self, point: DesignPoint) -> tuple[int, ...]:
        return tuple(id(point.bindings[swept]) for swept in self._swept_structure)

    def _build_variants(self) -> dict[tuple[int, ...], Snapshot]:
        """One snapshot per combination of structural options, keyed by the
        identity of the options a design point binds."""
        if not self._swept_structure:
            return {}
        variants = {}
        for point in self.design.points:
            key = self._variant_key(point)
            if key in variants:
                continue
            picks = {swept: point.bindings[swept] for swept in self._swept_structure}
            try:
                variants[key] = Snapshot(Assembly.of(self.model, picks=picks), self.window)
            except ModelDefinitionError as exc:
                chosen = ", ".join(
                    f"{self.assembly.by_object[owner].label}.{name}"
                    f"#{self._option(owner, name, point)}"
                    for owner, name in self._swept_structure)
                raise ModelDefinitionError(
                    f"design point {point.index} ({chosen}): {exc}") from exc
        return variants

    def _option(self, owner: Model, name: str, point: DesignPoint) -> int:
        value = self.assembly.by_object[owner].values[name]
        return point.levels[value.axis]

    def describe(self) -> list[dict[str, Any]]:
        rows = []
        for instance in self.assembly.instances:
            for field in instance.schema.fields:
                value = instance.values[field.name]
                rows.append({"instance": instance.label, "field": field.name,
                             "kind": field.kind,
                             "source": value.describe() if isinstance(value, Source) else None})
        return rows

    def _trial_seeds(self, selected: tuple[int, ...] | None) -> np.ndarray:
        """Selection always indexes the original point and replication coordinates."""
        shape = (len(self.design.points), self.replications)
        values = self.seeds
        if values is None:
            plan = _SeedPlan(self.seed, self.seeding, *shape)
            if self._derived is None or self._derived[0] != plan:
                if selected is not None:
                    return plan.selected(selected)
                self._derived = plan, plan.full()
            values = self._derived[1]
        grid = np.broadcast_to(values, shape)
        if selected is None:
            return grid.copy()
        points, reps = np.divmod(np.asarray(selected, dtype=np.intp), self.replications)
        return grid[points, reps, None]

    def only(self, *, trials, workers: int | None = 1,
             on_failure: str = "record", input_memory: int = 1 << 30) -> Results:
        """Rerun selected flattened trial indices with their original seeds."""
        selected = tuple(int(index) for index in trials)
        total = len(self.design.points) * self.replications
        if not selected or any(index < 0 or index >= total for index in selected):
            raise ExperimentConfigError(f"trial indices must be in [0, {total})")
        return self._execute(selected, workers, on_failure, input_memory)

    def run(self, *, workers: int | None = None,
            on_failure: str = "record", input_memory: int = 1 << 30) -> Results:
        """Run every trial; returns immutable :class:`Results`."""
        return self._execute(None, workers, on_failure, input_memory)

    def _execute(self, selected, workers, on_failure, input_memory):
        if input_memory < 1:
            raise ExperimentConfigError("input_memory must be positive")
        seeds = self._trial_seeds(selected)
        design = self.design if selected is None else self.design._select(
            [index // self.replications for index in selected])
        groups = self._groups if selected is None else self._groups_for(design)
        return self.snapshot.execute(
            design, seeds, groups, workers=workers, on_failure=on_failure,
            input_memory=input_memory, structural=bool(self._variants))

    def _groups_for(self, design: Design) -> tuple[Group, ...]:
        """Keep original destination positions while grouping by selected tree."""
        if not self._variants:
            return (self.snapshot.group(design, slice(None)),)
        positions: dict[tuple[int, ...], list[int]] = {}
        for point in design.points:
            positions.setdefault(self._variant_key(point), []).append(point.index)
        return tuple(self._variants[key].group(design._select(indices),
                                               np.asarray(indices, dtype=np.intp))
                     for key, indices in positions.items())
