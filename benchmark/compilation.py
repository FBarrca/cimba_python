"""Measure setup, cold compilation and warm execution in a fresh Python process.

Run one case per process, for example
`python -m benchmark.compilation stages --size 24`.
"""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from platform import python_version
from statistics import median
from time import perf_counter_ns

import numpy as np

import cimba as cb
from benchmark.first_run import peak_memory


class Stage(cb.Model):
    """Processing station whose subclasses supply different cost functions."""

    machine: cb.Resource = cb.Resource()
    service: cb.Input[float] = cb.inputs.dist.uniform(low=0.25, high=0.75)
    history: cb.Array[float] = cb.Array(16)
    costs: cb.Dataset = cb.Dataset()
    limit: cb.Param[int] = 128
    completed: int = 0
    elapsed: cb.Output[float]
    total: cb.Output[float] = 0.0

    @cb.on_start
    def open(self):
        self.completed = 0
        self.elapsed = 0.0

    @cb.function
    def cost(self, duration: float) -> float:
        return duration

    @cb.function
    def adjust(self, duration: float) -> float:
        return self.cost(duration) * (1.1 if self.completed % 8 == 0 else 1.0)

    @cb.function
    def record(self, duration: float) -> None:
        cost = self.adjust(duration)
        self.costs.record(cost)
        self.history[self.completed % len(self.history)] = cost
        self.total += cost
        self.completed += 1

    @cb.process
    def operate(self):
        while self.completed < self.limit:
            self.machine.acquire()
            duration = self.service.next()
            cb.hold(duration)
            self.record(duration)
            self.machine.release()
        self.elapsed = cb.now()

    @cb.on_end
    def close(self):
        self.total += self.costs.sample_mean()


class Plant(cb.Model):
    stations: list[Stage]
    total: cb.Output[float] = 0.0

    @cb.on_end
    def report(self):
        for i in range(len(self.stations)):
            self.total += self.stations[i].total


def _stage(index):
    rate = 0.5 + index / 32

    @cb.function
    def cost(self, duration: float) -> float:
        return rate * duration + 0.125

    return type(f"Stage{index}", (Stage,), {"cost": cost})


def _channel(index):
    """A distinct sensor process, with a different period and channel index."""
    period = 1.0 + index / 1000

    @cb.process
    def monitor(self):
        for _ in range(32):
            cb.hold(period)
            reading = self.signal.next()
            if reading > self.threshold:
                self.values[index] += reading

    monitor.__name__ = f"monitor_{index}"
    return monitor


def _sensors(count):
    class Sensors(cb.Model):
        values: cb.Array[float]
        threshold: cb.Param[float] = 0.2
        signal: cb.Input[float] = cb.inputs.dist.uniform()
        total: cb.Output[float] = 0.0
        weighted: cb.Output[float] = 0.0
        finished: cb.Output[float] = 0.0

        @cb.on_end
        def report(self):
            for i in range(len(self.values)):
                self.total += self.values[i]
                self.weighted += (i + 1) * self.values[i]
            self.finished = cb.now()

    methods = {_method.__name__: _method for _method in map(_channel, range(count))}
    model = type("SensorNetwork", (Sensors,), methods)()
    model.values = cb.Array(count)
    return model


def configure_inventory():
    """Use the same historical inputs for first-run and fresh-experiment timings."""
    from tutorial import multi_echelon_inventory as inv

    model = inv.MultiEchelonInventory()
    demand, delays = inv.load_data()
    panel = cb.inputs.bootstrap.joint(
        {node: demand[:, node - 1] for node in range(1, inv.NUM_NODES)},
        mean_block=round(len(demand) ** (1 / 3)), tag="facility-demand")
    for node in panel:
        model.facilities[node].demand = panel[node]
    model.lead_time_delay = cb.inputs.bootstrap.iid(delays)
    window = cb.Window(warmup=inv.WARMUP, duration=inv.DURATION)
    outputs = tuple((node, field) for node in model.facilities
                    for field in ("avg_on_hand", "service_level"))
    return model, window, outputs


def configure(case, size):
    if case == "fulfillment":
        from benchmark import fulfillment

        return fulfillment.configure(size)
    if case == "park":
        from tutorial.tut_3_1 import Park, PARK_OPEN

        model = Park()
        window = cb.Window(duration=PARK_OPEN, cooldown=2000)
        return model, window, ((model, "n_visitors"), (model, "avg_time_in_park"),
                               (model, "avg_rides"), (model, "avg_waiting"))
    if case == "inventory":
        return configure_inventory()
    if case == "stages":
        model = Plant()
        model.stations = [_stage(i)() for i in range(size)]
        outputs = [(model, "total")]
        outputs.extend((s, field) for s in model.stations for field in ("total", "elapsed"))
        return model, cb.Window(), outputs
    model = _sensors(size)
    return model, cb.Window(), ((model, "total"), (model, "weighted"), (model, "finished"))


def fingerprint(result, outputs):
    digest = sha256(result.seeds.tobytes() + result.failed.tobytes())
    for model, field in outputs:
        digest.update(np.asarray(getattr(result[model], field)).tobytes())
    return digest.hexdigest()


def measure(case, size, repeats):
    configured = perf_counter_ns()
    model, window, outputs = configure(case, size)
    start = perf_counter_ns()
    experiment = cb.Experiment(model, replications=1, window=window, seed=42)
    prepared = perf_counter_ns()
    first = experiment.run(workers=1, on_failure="raise")
    finished = perf_counter_ns()
    memory = peak_memory()
    if case == "fulfillment":
        from benchmark import fulfillment

        fulfillment.validate(model, first)
    elif case == "sensors":
        np.testing.assert_allclose(first[model].finished.values, 32 * (1 + (size - 1) / 1000))
    expected = fingerprint(first, outputs)
    warm = []
    for _ in range(repeats):
        begin = perf_counter_ns()
        result = experiment.run(workers=1, on_failure="raise")
        warm.append((perf_counter_ns() - begin) / 1e6)
        if fingerprint(result, outputs) != expected:
            raise RuntimeError(f"{case} changed results across repetitions")
    return {
        "case": case, "size": size if case in {"stages", "sensors", "fulfillment"} else None,
        "python": python_version(), "numba": version("numba"), "llvmlite": version("llvmlite"),
        "numpy": np.__version__, "cimba": cb.__version__,
        "compiled_classes": first.meta.compile.misses,
        "model_ms": (start - configured) / 1e6,
        "setup_ms": (prepared - start) / 1e6,
        "compile_ms": first.meta.compile.wall_time * 1000,
        "first_native_ms": first.meta.native_wall_time * 1000,
        "first_result_ms": (finished - start) / 1e6,
        "warm_ms": median(warm),
        "sha256": expected,
        **memory,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sizes = {"stages": 24, "sensors": 128, "fulfillment": 16}
    parser.add_argument("case", choices=("inventory", "park", *sizes))
    parser.add_argument("--size", type=int, help="stage classes, sensor callbacks or shipping zones")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.size is not None and args.case not in sizes:
        parser.error("--size requires a scalable case")
    size = args.size if args.size is not None else sizes.get(args.case, 1)
    if size < 1 or args.repeats < 1:
        parser.error("--size and --repeats must be positive")
    print(json.dumps(measure(args.case, size, args.repeats)))


if __name__ == "__main__":
    main()
