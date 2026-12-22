"""One executor for ordinary, focused, structural and optimizer batches."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic, process_time

import numpy as np

from cimba.compiler import Compilation
from cimba.engine.runtime import CaptureBatch, worker_limit
from cimba.results import Results, RunMeta
from cimba.schema import Assembly

from .bindings import TrialBlocks
from .collect import Collector
from .descriptors import Descriptors
from .design import Design
from .plan import Columns, PreparedTree, TrialPlan
from .retries import retry
from .rows import RowCache
from .settings import ExperimentConfigError


@dataclass(eq=False)
class Group:
    plan: TrialPlan
    columns: Columns
    prepare: Callable[[], PreparedTree]
    positions: slice | np.ndarray
    reserved: Descriptors | None = field(default=None, init=False)


class _Accounting:
    def __init__(self, workers: int | None, run_blocks: Callable):
        self.workers = workers
        self.worker_limit = worker_limit(workers)
        self.run_blocks = run_blocks
        self.chunks = 0
        self.compilation = Compilation()
        self.compile_wall = 0.0
        self.native_wall = 0.0
        self.native_cpu = 0.0
        self.native_failed = 0
        self.extensions = 0
        self.predictions: int | None = None
        self.batches = []
        self.started = monotonic()

    def prepare(self, group: Group) -> PreparedTree:
        started = monotonic()
        with self.compilation.active():
            prepared = group.prepare()
        self.compile_wall += monotonic() - started
        return prepared

    def native(self, trials: TrialBlocks, start: int, stop: int) -> None:
        # Prepare tensors and launch threads for the same set of active workers.
        workers = min(self.worker_limit, stop - start)
        started, cpu_started = monotonic(), process_time()
        for model, counters in trials.predictions.items():
            if model is not None:
                model.prepare(workers, sum(map(len, counters)))
        for problem in trials.prepared.problems:
            problem.prepare(workers)
        self.native_failed += self.run_blocks(trials.blocks[start:stop], workers=workers)
        if trials.predictions:
            requests = sum(int(a.sum()) for counters in trials.predictions.values() for a in counters)
            self.predictions = (self.predictions or 0) + requests
        elapsed, cpu = monotonic() - started, process_time() - cpu_started
        self.native_wall += elapsed
        self.native_cpu += cpu
        self.batches.append({
            "trials": stop - start,
            "candidates": (stop - 1) // trials.reps - start // trials.reps + 1,
            "native_wall_time": elapsed,
            "native_cpu_time": cpu,
        })

    def metadata(self, variants: int) -> RunMeta:
        elapsed = monotonic() - self.started
        timing = {
            "wall_time": elapsed,
            "compile": {"misses": self.compilation.misses, "wall_time": self.compile_wall},
        }
        totals = {"extensions": self.extensions, "native_failed": self.native_failed}
        if self.predictions is not None:
            timing["predictions"] = {"requests": self.predictions}
        if variants:
            return RunMeta({"workers": self.workers, **timing, **totals, "variants": variants})
        native = {
            "native_wall_time": self.native_wall,
            "native_cpu_time": self.native_cpu,
            "native_calls": len(self.batches),
        }
        batches = {"native_batches": tuple(self.batches)}
        host = {"host_wall_time": elapsed - self.native_wall}
        if self.chunks > 1:
            return RunMeta({"workers": self.workers, "chunks": self.chunks,
                            **batches, **native, **host, **timing, **totals})
        return RunMeta({"workers": self.workers, **timing, **native, **batches, **host, **totals})


def _run_chunk(trials: TrialBlocks, cache: RowCache, memory: int, stats: _Accounting):
    def rerun(start: int, stop: int) -> None:
        stats.native(trials, start, stop)

    stats.chunks += 1
    tables = trials.tables
    with CaptureBatch(trials.headers, len(tables.entities), tables.capture_indices) as captures:
        stats.native(trials, 0, len(trials.blocks))
        stats.extensions += retry(trials, cache, memory, rerun)
        return captures.detach()


def execute(assembly: Assembly, design: Design, seeds: np.ndarray,
            groups: tuple[Group, ...], cache: RowCache, run_blocks: Callable, *,
            workers: int | None, on_failure: str, input_memory: int,
            captures: bool, structural: bool) -> Results:
    if input_memory < 1:
        raise ExperimentConfigError("input_memory must be positive")
    if on_failure not in {"record", "raise"}:
        raise ExperimentConfigError("on_failure must be record or raise")
    stats = _Accounting(workers, run_blocks)
    collector = Collector(assembly, design, seeds, structural, captures)
    for group in groups:
        local = seeds[group.positions]
        prepared = tables = None
        queue_sizes: dict[int, int] = {}
        for chunk in group.columns.schedule.chunks(local, input_memory):
            if prepared is None or tables is None:
                prepared = stats.prepare(group)
                tables = (group.reserved or prepared.capturing) if captures else prepared.quiet
                collector.register(group.plan, group.columns, tables, group.positions)
            rows = cache.fetch(chunk.requests, input_memory)
            trials = TrialBlocks(group.plan.layout, prepared, group.columns,
                                 local[:, chunk.replications], rows, tables)
            del rows
            try:
                captured = _run_chunk(trials, cache, input_memory, stats)
                stats.native_failed += trials.check_replays()
                collector.write(group.plan, trials, captured, group.positions,
                                chunk.replications, on_failure)
            finally:
                trials.release_logs()
            # Keep only the smallest sample count per queue across the group.
            # Failed trials invalidate the hint. Focused runs own separate groups.
            if captured is not None:
                for index in tables.queues:
                    n = min(len(pair[0]) if pair is not None else 0 for pair in captured[index])
                    queue_sizes[index] = min(queue_sizes.get(index, n), n)
            # Release the block and its row pins before fetching the next chunk.
            del trials, captured
        if queue_sizes and tables is not None:
            group.reserved = tables.reserve_queues(queue_sizes)
    outcomes, reasons = collector.finish()
    return Results(outcomes, collector.failed, reasons, seeds,
                   stats.metadata(len(groups) if structural else 0), design)
