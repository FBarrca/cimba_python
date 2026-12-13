"""Compare the README M/M/1 queue with SimPy, checking every replication.

Run with: uv run --locked --with simpy==4.1.2 python -m benchmark.simpy_queue
Keep engine imports local so a fresh worker can time from the first import.
"""

import argparse
from contextlib import nullcontext
from functools import partial
from importlib.metadata import PackageNotFoundError, version
import json
from math import isfinite
from multiprocessing import get_context
import platform
from statistics import median
from time import perf_counter


def experiment(args):
    import cimba as cb
    from tutorial.tut_1_1 import MM1

    return cb.Experiment(MM1(), replications=args.replications, seed=args.seed,
                         window=cb.Window(warmup=args.warmup, duration=args.duration))


def native(study, workers):
    result = study.run(workers=workers, on_failure="raise")
    return result[study.model].avg_queue_length.values[0]


def simpy_trial(gaps, services, warmup, duration):
    import simpy

    env = simpy.Environment()
    queue = simpy.Container(env)
    area = 0.0
    last = warmup
    level = 0

    def observe():
        # Keep the level across warmup and integrate only the measured interval.
        nonlocal last, level, area
        now = env.now
        if now > last:
            area += (now - last) * level
            last = now
        level = queue.level

    def arrivals():
        for gap in gaps:
            yield env.timeout(gap)
            yield queue.put(1)
            observe()
        raise RuntimeError("arrival trace ended before the simulation window")

    def server():
        while True:
            yield queue.get(1)
            observe()
            yield env.timeout(next(services))

    gaps, services = iter(gaps), iter(services)
    env.process(arrivals())
    env.process(server())
    env.run(until=warmup + duration)
    observe()
    if next(gaps, None) is not None or next(services, None) is not None:
        raise RuntimeError("SimPy consumed fewer draws than PyCimba")
    return area / duration


def shared_draws(reference):
    # Replay the actual floats consumed by each trial. A long run can exceed
    # a gigabyte, so send only trial indices to the pool during measurements.
    inputs = reference.interarrival, reference.service_time
    total = sum(int(record.consumed.sum()) for record in inputs)
    buffer = get_context("spawn").RawArray("d", total)
    values = memoryview(buffer).cast("B").cast("d")
    offsets = []
    end = 0
    for i in range(reference.interarrival.consumed.shape[1]):
        start = end
        gaps, services = (record.prefix(0, i) for record in inputs)
        mid = start + len(gaps)
        end = mid + len(services)
        values[start:mid] = memoryview(gaps)
        values[mid:end] = memoryview(services)
        offsets.append((start, mid, end))
    return buffer, offsets


def load_draws(buffer, offsets, warmup, duration):
    global _trials
    values = memoryview(buffer).cast("B").cast("d").toreadonly()
    _trials = [(values[start:mid], values[mid:end], warmup, duration)
               for start, mid, end in offsets]


def replay(i):
    return simpy_trial(*_trials[i])


def timed(run):
    start = perf_counter()
    result = run()
    return (perf_counter() - start) * 1_000, result


def first_run(engine, args):
    if engine == "pycimba":
        return timed(lambda: native(experiment(args), 1))
    return timed(lambda: list(map(replay, range(args.replications))))


def fresh(engine, args, data):
    # The input buffer is shared before the timer starts. Neither simulation
    # library has been imported in the new interpreter.
    with get_context("spawn").Pool(1, initializer=load_draws, initargs=data) as pool:
        return pool.apply(first_run, (engine, args))


def compare(args, expected, phase, workers, pycimba, simpy):
    import numpy as np

    runs = {"pycimba": pycimba, "simpy": simpy}
    times = {key: [] for key in runs}
    for i in range(args.repeats):
        for name in (runs if i % 2 == 0 else reversed(runs)):
            elapsed, actual = runs[name]()
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10,
                                       equal_nan=False, err_msg=f"{name} {phase} run {i + 1}")
            times[name].append(elapsed)
    cb_ms, simpy_ms = median(times["pycimba"]), median(times["simpy"])
    print(json.dumps({
        "python": platform.python_version(), "pycimba": version("pycimba"),
        "numba": version("numba"), "simpy": version("simpy"),
        "phase": phase, "workers": workers, "replications": args.replications,
        "duration": args.duration, "warmup": args.warmup, "seed": args.seed,
        "mean_queue": float(expected.mean()), "pycimba_ms": cb_ms, "simpy_ms": simpy_ms,
        "speedup": simpy_ms / cb_ms, "samples_ms": times,
    }), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[1])
    parser.add_argument("--replications", type=int, default=100)
    parser.add_argument("--duration", type=float, default=1_000)
    parser.add_argument("--warmup", type=float, default=100)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--first", action="store_true", help="also time first use on one worker")
    args = parser.parse_args(argv)
    if min(args.replications, args.repeats, *args.workers) < 1:
        parser.error("workers, replications and repeats must be positive")
    if not isfinite(args.duration + args.warmup) or args.duration <= 0 or args.warmup < 0:
        parser.error("use a finite, positive duration and nonnegative warmup")
    try:
        version("simpy")
    except PackageNotFoundError:
        parser.error("install SimPy or use uv run --locked --with simpy==4.1.2")

    study = experiment(args)
    reference = study.run(workers=1, on_failure="raise")[study.model]
    expected = reference.avg_queue_length.values[0]
    data = (*shared_draws(reference), args.warmup, args.duration)
    if args.first:
        compare(args, expected, "first", 1, partial(fresh, "pycimba", args, data),
                partial(fresh, "simpy", args, data))

    load_draws(*data)
    for count in args.workers:
        group = (get_context("spawn").Pool(count, initializer=load_draws, initargs=data)
                 if count > 1 else nullcontext())
        with group as pool:
            indices = range(args.replications)
            run_python = (partial(pool.map, replay, indices, chunksize=1) if pool
                          else lambda: list(map(replay, indices)))
            run_native = partial(native, study, count)
            # Prime both configurations, including process startup and imports.
            run_native()
            run_python()
            compare(args, expected, "warm", count, partial(timed, run_native),
                    partial(timed, run_python))


if __name__ == "__main__":
    main()
