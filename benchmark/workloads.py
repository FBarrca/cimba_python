"""Time public PyCimba operations and check their results across repeated runs.

Run from the project root with `uv run --locked python -m benchmark.workloads`.
Each JSON line reports one workload. Compare the hashes before comparing times.
"""

import argparse
from functools import partial
from hashlib import sha256
import json
from statistics import median
from time import perf_counter_ns

import numpy as np

import cimba as cb
from cimba import inputs
from benchmark.mm1 import MM1Bench


class Leaf(cb.Model):
    rate: cb.Param[float]
    stock: int = 0
    active: bool = True
    spare: float = 3.5

    def __init__(self, rate=1.0):
        self.rate = rate


class Network(cb.Model):
    nodes: list[Leaf]
    scale: cb.Param[float]
    total: cb.Output[float]

    def __init__(self, *, size, scale):
        self.nodes = [Leaf() for _ in range(size)]
        self.scale = scale

    @cb.process
    def measure(self):
        rate = 0.0
        for i in range(len(self.nodes)):
            rate += self.nodes[i].rate
        self.total = self.scale * rate


class Choice(cb.Model):
    leaf: Leaf
    scale: cb.Param[float]
    total: cb.Output[float]

    def __init__(self, *, leaf, scale):
        self.leaf = leaf
        self.scale = scale

    @cb.process
    def measure(self):
        self.total = self.scale * self.leaf.rate


class Read(cb.Model):
    n: cb.Param[int] = 1
    x: cb.Input[float] = inputs.dist.exponential(mean=1.5)
    total: cb.Output[float]

    @cb.process
    def read(self):
        total = 0.0
        for _ in range(self.n):
            total += self.x.next()
        self.total = total


class Server(cb.Model):
    resource: cb.Resource = cb.Resource(capacity=1)


class Pool(cb.Model):
    servers: list[Server]
    pool: list[cb.Ref[cb.Resource]]
    total: cb.Output[int] = 0

    @cb.process
    def use(self):
        for _ in range(4096):
            index = cb.acquire_any(self.pool)
            self.pool[index].release()
            self.total += index + 1


class Contended(cb.Model):
    servers: list[Server]
    pool: list[cb.Ref[cb.Resource]]
    total: cb.Output[float] = 0.0

    @cb.process(copies=12)
    def use(self):
        for _ in range(1000):
            index = cb.acquire_any(self.pool)
            cb.hold(1.0)
            self.total += cb.now() + index
            self.pool[index].release()


class SharedRows(cb.Model):
    scale: cb.Param[int]
    x: cb.Input[float]
    y: cb.Input[float]
    total: cb.Output[float]

    @cb.process
    def read(self):
        self.total = self.x.next() + self.y.next() + self.scale


def fingerprint(value, outputs):
    digest = sha256()
    arrays = outputs(value)
    if isinstance(value, cb.Results):
        arrays = (value.seeds, value.failed, *arrays)
    for array in arrays:
        array = np.asarray(array)
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def measure(name, operation, outputs, repeats):
    # Prime class compilation and any caches specific to this operation.
    expected = fingerprint(operation(), outputs)
    times = []
    native = []
    report = {"case": name, "sha256": expected}
    for _ in range(repeats):
        started = perf_counter_ns()
        value = operation()
        times.append((perf_counter_ns() - started) / 1e6)
        if fingerprint(value, outputs) != expected:
            raise RuntimeError(f"{name} changed results across repetitions")
        if isinstance(value, cb.Results):
            report["extensions"] = value.meta.extensions
            if "native_calls" in value.meta:
                report["native_calls"] = value.meta.native_calls
                native.append(value.meta.native_wall_time * 1000)
        del value
    if native:
        report["native_ms"] = median(native)
    print(json.dumps({**report, "median_ms": median(times), "samples_ms": times}))


def inventory_case(repeats):
    from benchmark.compilation import configure_inventory

    model, window, fields = configure_inventory()

    def fresh_run():
        experiment = cb.Experiment(model, replications=20, window=window, seed=123)
        return experiment.run(workers=4, on_failure="raise")

    def outputs(result):
        for owner, name in fields:
            yield getattr(result[owner], name)

    measure("inventory_fresh", fresh_run, outputs, repeats)


def captured_queue_cases(order, repeats):
    """Run each order in a fresh process to isolate prior allocation effects."""
    if order == "after-queue":
        uncaptured = cb.Experiment(MM1Bench(), seed=42)
        for _ in range(3):
            uncaptured.run(workers=1, on_failure="raise")

    model = MM1Bench()
    model.arrivals = cb.Store()
    model.arrivals.capture()

    def outputs(result):
        yield result[model].mean_system_time
        yield from result[model].arrivals.trial(0, 0)

    for label, jobs in (("50k", 50_000), ("200k", 200_000), ("50k_again", 50_000)):
        model.jobs = jobs
        experiment = cb.Experiment(model, seed=42)
        run = partial(experiment.run, workers=1, on_failure="raise")
        measure(f"captured_{label}", run, outputs, repeats)


def controls(repeats):
    """Separate fresh configuration and seed costs from warm execution."""
    network = Network(size=100, scale=cb.sweep(*range(128)))
    measure("network_construction", lambda: cb.Experiment(network, replications=4),
            lambda exp: (exp.design.levels(network.scale),), repeats)

    leaves = [Leaf(float(i)) for i in range(1, 5)]
    choice = Choice(leaf=cb.sweep(*leaves), scale=cb.sweep(*range(64)))

    def fresh(seeding):
        experiment = cb.Experiment(choice, replications=32, seed=42, seeding=seeding)
        return experiment.run(workers=1, on_failure="raise")

    for mode in ("common", "independent"):
        measure(f"fresh_{mode}", partial(fresh, mode), lambda r: (r[choice].total,), repeats)

    model = SharedRows()
    model.scale = cb.sweep(*range(256))
    model.x = inputs.row_source("x", [1], lambda rng, n: rng.random(n), length_hint=16)
    model.y = inputs.row_source("y", [1], lambda rng, n: rng.random(n), length_hint=16)
    rows = cb.Experiment(model, replications=32, seed=41)
    measure("shared_rows", partial(rows.run, workers=4, on_failure="raise"),
            lambda r: (r[model].total,), repeats)

    pool = Contended()
    pool.servers = [Server() for _ in range(8)]
    pool.pool = [server.resource for server in pool.servers]
    pool.pool += [pool.servers[0].resource, pool.servers[3].resource]
    contended = cb.Experiment(pool, seed=42)
    measure("pool_contended", partial(contended.run, workers=1, on_failure="raise"),
            lambda r: (r[pool].total,), repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7, help="timed calls after priming (default 7)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--capture-order", choices=("first", "after-queue"),
                       help="only time captured queues, optionally after three uncaptured runs")
    group.add_argument("--controls", action="store_true",
                       help="time fresh setup, seed derivation, row sharing and contention")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.capture_order:
        captured_queue_cases(args.capture_order, args.repeats)
        return
    if args.controls:
        controls(args.repeats)
        return

    def run(name, model, replications=1, *, workers=1, seeding="common",
            output="total", input_memory=1 << 30):
        experiment = cb.Experiment(model, replications=replications, seed=42, seeding=seeding)

        def execute():
            return experiment.run(workers=workers, input_memory=input_memory, on_failure="raise")

        def outputs(result):
            yield getattr(result[model], output)
            if isinstance(model, Read):
                yield result[model].x.consumed
                yield result[model].x.extended

        measure(name, execute, outputs, args.repeats)

    run("queue", MM1Bench(), output="mean_system_time")

    network = Network(size=100, scale=cb.sweep(*range(128)))
    run("network", network, 4)

    leaves = [Leaf(float(i)) for i in range(1, 5)]
    choice = Choice(leaf=cb.sweep(*leaves), scale=cb.sweep(*range(64)))
    run("structural_common", choice, 32)
    run("structural_independent", choice, 32, seeding="independent")

    reader = Read()
    reader.n = 100_000
    result = cb.Experiment(reader, seed=42).run(workers=1, on_failure="raise")
    measure("replay", lambda: result[reader].x.rows(0, 0), lambda row: (row,), args.repeats)

    reader.n = 100
    reader.x = inputs.row_source("x", [1.0], lambda rng, n: rng.random(n), length_hint=16)
    run("extend", reader, 128, workers=4)
    run("extend_chunked", reader, 128, workers=4, input_memory=4096)

    pool = Pool()
    pool.servers = [Server() for _ in range(256)]
    pool.pool = [server.resource for server in pool.servers]
    run("pool_uncontended", pool)
    inventory_case(args.repeats)


if __name__ == "__main__":
    main()
