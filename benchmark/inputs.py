"""Measure input preparation, native reads, replay and cache reuse in fresh processes."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from statistics import median
from time import perf_counter

import numpy as np

import cimba as cb
from cimba import inputs
from benchmark.comparison import compare
from benchmark.first_run import peak_memory


SHARED = ("short-iid", "short-stationary", "sequence")
CASES = (*SHARED, "indexed", "single", "batch", "joint", "record")
JOBS = 16_384
HORIZON = 4096


class Daily(cb.Model):
    value: cb.Series[float] = cb.Series(step=1)
    total: cb.Output[float] = 0.0

    @cb.process
    def read(self):
        for day in range(8):
            self.total += self.value.now()
            cb.hold(1)


class Sequential(cb.Model):
    value: cb.Input[float]
    total: cb.Output[float] = 0.0

    @cb.process
    def read(self):
        for _ in range(JOBS):
            self.total += self.value.next()


class Panel(cb.Model):
    value: cb.Series[float] = cb.Series(step=1)
    related: cb.Series[float] = cb.Series(step=1)
    scale: cb.Param[float] = 1.0
    total: cb.Output[float] = 0.0

    @cb.process
    def read(self):
        for day in range(HORIZON):
            self.total += self.scale * (self.value.at(day) + self.related.at(day))


class Single:
    def generate(self, rng, length):
        return rng.random(length)


class Batch:
    def generate_batch(self, rngs, length):
        return np.stack([rng.random(length) for rng in rngs])


class Related:
    def generate_batch(self, rngs, length):
        values = np.stack([rng.random(length) for rng in rngs])
        return np.stack((values, 2 * values), axis=-1)


def configure(case):
    if case.startswith("short-"):
        model = Daily()
        data = np.arange(128, dtype=float)
        if hasattr(inputs, "generated"):
            from tutorial.multi_echelon_inventory import stationary

            def independent(rng, n):
                return rng.choice(data, size=n)

            draw = independent if case == "short-iid" else stationary(data, mean_block=5)
            model.value = inputs.generated(draw)
        else:
            # The comparison interpreter on 0.11 only has bootstrap sources.
            model.value = (inputs.bootstrap.iid(data) if case == "short-iid" else
                           inputs.bootstrap.stationary(data, mean_block=5))
        return model, 1024, 8, cb.Window(duration=8)
    if case in {"sequence", "indexed"}:
        if case == "indexed":
            # Keep the other cases runnable with a 0.11 interpreter.
            class Indexed(cb.Model):
                value: cb.IndexedInput[float] = cb.IndexedInput(size=JOBS)
                total: cb.Output[float] = 0.0

                @cb.process
                def read(self):
                    for i in range(JOBS):
                        self.total += self.value[JOBS - 1 - i]

            model = Indexed()
        else:
            model = Sequential()
        model.value = inputs.dist.dice(low=1, high=100, tag="jobs")
        return model, 64, JOBS, cb.Window()
    model = Panel()
    model.scale = cb.sweep(1.0, 2.0)
    if case in {"single", "batch"}:
        generator = Single() if case == "single" else Batch()
        model.value = inputs.generated(generator, tag="sales")
        model.related = inputs.trace(np.zeros(HORIZON))
    else:
        panel = inputs.generated(Related(), columns=("a", "b"), tag="sales",
                                 record=case == "record")
        model.value, model.related = panel["a"], panel["b"]
    return model, 128, HORIZON, cb.Window(duration=HORIZON)


def measure(case, workers, memory, repeats):
    model, reps, length, window = configure(case)

    def prepare():
        return cb.Experiment(model, seed=844, replications=reps, window=window)

    def execute(study):
        return study.run(workers=workers, input_memory=memory, on_failure="raise")

    def verify(result):
        out = result[model]
        if result.meta.extensions or not np.all(out.value.consumed == length):
            raise RuntimeError(f"unexpected consumption in {case}")
        if isinstance(model, Panel):
            np.testing.assert_array_equal(out.total[1], 2 * out.total[0])
        return sha256(out.total.values.tobytes() + result.seeds.tobytes()).hexdigest()

    start = perf_counter()
    study = prepare()
    first = execute(study)
    first_ms = (perf_counter() - start) * 1000
    expected = verify(first)
    fresh, warm, replay = [], [], []
    for _ in range(repeats):
        start = perf_counter()
        study = prepare()
        result = execute(study)
        fresh.append((perf_counter() - start) * 1000)
        if verify(result) != expected or result.meta.compile.misses:
            raise RuntimeError(f"unexpected compilation or change in {case}")
        start = perf_counter()
        again = execute(study)
        warm.append((perf_counter() - start) * 1000)
        if verify(again) != expected:
            raise RuntimeError(f"warm run changed {case}")
        start = perf_counter()
        row = result[model].value.rows(0, reps - 1)
        replay.append((perf_counter() - start) * 1000)
        if row.size != length:
            raise RuntimeError(f"unexpected replay length in {case}")

    # Rebind a different source without changing the model's compiled class.
    model.value = inputs.trace(np.ones(length))
    rebound = execute(prepare())
    if rebound.meta.compile.misses:
        raise RuntimeError(f"rebinding recompiled {case}")
    return {
        "case": case, "cimba": cb.__version__, "numba": version("numba"),
        "replications": reps, "length": length, "workers": workers,
        "compiled_classes": first.meta.compile.misses,
        "rebind_compilations": rebound.meta.compile.misses,
        "compile_ms": first.meta.compile.wall_time * 1000, "first_result_ms": first_ms,
        "first_native_ms": first.meta.native_wall_time * 1000,
        "fresh_ms": median(fresh), "warm_ms": median(warm), "replay_ms": median(replay),
        "cached_bytes": study.snapshot._row_bytes, "chunks": first.meta.get("chunks", 1),
        "extensions": first.meta.extensions, "sha256": expected, **peak_memory(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, help="run one measurement in this process")
    parser.add_argument("--samples", type=int, default=3, help="fresh processes for each case")
    parser.add_argument("--repeats", type=int, default=5, help="repetitions after compilation")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--memory", type=int, default=64 << 20, help="input_memory in bytes")
    parser.add_argument("--baseline-python", help="previous Python for the three shared cases")
    args = parser.parse_args()
    if min(args.workers, args.memory, args.samples, args.repeats) < 1:
        parser.error("all counts must be positive")
    if args.case:
        print(json.dumps(measure(args.case, args.workers, args.memory, args.repeats)))
        return
    hashes = {}
    for case in CASES:
        options = ["--case", case, "--workers", str(args.workers), "--memory", str(args.memory),
                   "--repeats", str(args.repeats)]
        baseline = args.baseline_python if case in SHARED else None
        row, = compare("benchmark.inputs", options, args.samples, baseline)
        hashes[case] = row["sha256"]
        print(json.dumps(row), flush=True)
    for a, b in (("sequence", "indexed"), ("single", "batch"), ("joint", "record")):
        if hashes[a] != hashes[b]:
            raise RuntimeError(f"outputs differ between {a} and {b}")


if __name__ == "__main__":
    main()
