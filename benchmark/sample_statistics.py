"""Measure summary and paired statistics on complete and partially failed grids."""

import argparse
from hashlib import sha256
import json
from statistics import median
from time import perf_counter_ns

import numpy as np

import cimba as cb
from benchmark.comparison import compare


def _time(operation, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        operation()
        times.append((perf_counter_ns() - start) / 1e6)
    return median(times)


def inventory_batch(repeats):
    """Include simulation and reporting for 120 new candidates on shared seeds."""
    from scipy.stats import t
    from tutorial.policy_optimization import WINDOW, Store, store_cost, tunable_min_max

    store = Store()
    store.policy = policy = tunable_min_max()
    grid = np.random.default_rng(42).choice(80 * 150, size=120, replace=False)
    candidates = [{policy.minimum: int(i % 80), policy.maximum: 100 + int(i // 80)}
                  for i in grid]

    def evaluate():
        # A fresh study prevents a cached evaluation from bypassing the batch.
        study = cb.Optimization(store, minimize=lambda r: store_cost(r, store),
                                replications=32, window=WINDOW, seed=11)
        return study.evaluate(candidates, workers=4, on_failure="raise")

    evaluations = evaluate()
    values = np.stack([record.samples for record in evaluations])
    means = values.mean(axis=1)
    std = values.std(axis=1, ddof=1)
    bounds = t.interval(.95, 31, loc=means, scale=std / np.sqrt(32))
    for field, expected in zip(("n", "mean", "std", "lower", "upper"),
                               (32, means, std, *bounds)):
        np.testing.assert_allclose([getattr(e.estimate, field) for e in evaluations], expected)
    return {"case": "inventory_batch", "points": len(candidates), "replications": 32,
            "workers": 4, "evaluate_ms": _time(evaluate, repeats),
            "sha256": sha256(values.data).hexdigest()}


def measure(points, replications, repeats, intervals):
    rng = np.random.default_rng(42)
    # Exact integer totals keep the cross-version digest independent of
    # reduction order. Two distinct observations guarantee estimable intervals.
    values = rng.integers(0, 1000, (points, replications)).astype(float)
    values[:, 0] = np.arange(points)
    values[:, 1] = -1 - values[:, 0]
    for name in ("complete", "failed"):
        if name == "failed":
            values = values.copy()
            tail = values[:, 2:]
            tail[rng.random(tail.shape) < .05] = np.nan

        samples = cb.Samples(values)
        row = {"case": name, "points": points, "replications": replications}
        if hasattr(samples, "summary"):
            def summarize():
                return samples.summary().confidence_interval(.95)

            def paired():
                return samples.compare(a=0, b=1).confidence_interval(.95)

            summary = samples.summary()
            change = samples.compare(a=0, b=1)
            count, pair_count = summary.count, change.count
            np.testing.assert_allclose(samples.mean(), summary.mean)
            np.testing.assert_allclose(samples.std(), summary.std)
            np.testing.assert_allclose(samples.quantile(.95), np.nanquantile(values, .95, axis=1))
            for key, operation in (
                ("mean", samples.mean), ("std", samples.std),
                ("quantile", lambda: samples.quantile(.95)),
                ("summary", samples.summary), ("compare", lambda: samples.compare(a=0, b=1)),
            ):
                row[key + "_ms"] = _time(operation, repeats)
        else:
            # 0.11 always calculates t intervals, so compare like for like.
            from cimba import analysis

            def summarize():
                return analysis.summary(samples)

            def paired():
                return analysis.compare(samples, a=0, b=1)

            summary = summarize()
            change = paired()
            count, pair_count = summary.n, change.n

        differences = values[1] - values[0]
        np.testing.assert_array_equal(count, np.isfinite(values).sum(axis=1))
        np.testing.assert_allclose(summary.mean, np.nanmean(values, axis=1))
        np.testing.assert_allclose(summary.std, np.nanstd(values, axis=1, ddof=1))
        np.testing.assert_equal(pair_count, np.isfinite(differences).sum())
        np.testing.assert_allclose(change.difference, np.nanmean(differences))
        if intervals:
            from scipy.stats import t

            for key, operation, mean, std, n in (
                ("summary_ci_ms", summarize, summary.mean, summary.std, count),
                ("compare_ci_ms", paired, change.difference, np.nanstd(differences, ddof=1), pair_count),
            ):
                result = operation()
                bounds = result if isinstance(result, tuple) else (result.lower, result.upper)
                expected = t.interval(.95, n - 1, loc=mean, scale=std / np.sqrt(n))
                np.testing.assert_allclose(bounds, expected, atol=1e-10)
                row[key] = _time(operation, repeats)

        digest = sha256(np.asarray(count, dtype="<i8").tobytes())
        digest.update(np.asarray(summary.mean, dtype="<f8").tobytes())
        digest.update(np.array([pair_count, change.difference], dtype="<f8").tobytes())
        yield dict(row, sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=2048)
    parser.add_argument("--replications", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--samples", type=int, default=3, help="fresh processes for each build")
    parser.add_argument("--intervals", action="store_true", help="time SciPy confidence intervals")
    parser.add_argument("--optimizer", action="store_true", help="also evaluate 120 inventory policies")
    parser.add_argument("--baseline-python", help="compare with a SciPy-enabled installation")
    parser.add_argument("--single", action="store_true", help="measure in this process only")
    args = parser.parse_args()
    if min(args.points, args.replications) < 2 or min(args.repeats, args.samples) < 1:
        parser.error("use at least two points and replications, and positive repeats and samples")
    options = ["--single", "--points", str(args.points), "--replications", str(args.replications),
               "--repeats", str(args.repeats)]
    if args.intervals or args.baseline_python:
        options.append("--intervals")
    if args.optimizer:
        options.append("--optimizer")
    rows = (measure(args.points, args.replications, args.repeats, args.intervals) if args.single else
            compare("benchmark.sample_statistics", options, args.samples, args.baseline_python))
    for row in rows:
        print(json.dumps(row), flush=True)
    if args.single and args.optimizer:
        print(json.dumps(inventory_batch(args.repeats)), flush=True)


if __name__ == "__main__":
    main()
