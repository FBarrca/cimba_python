"""Time all native distributions and verify replay of every generated value."""

import argparse
from hashlib import sha256
import json
from statistics import median
from time import perf_counter

import numpy as np

import cimba as cb
from cimba.inputs import dist
from benchmark.comparison import compare


def catalogue():
    return [
        dist.exponential(mean=2), dist.normal(mean=3, sd=2),
        dist.gamma(shape=2, scale=3), dist.lognormal(mean=0, sigma=1),
        dist.weibull(shape=2, scale=3), dist.poisson(mean=4),
        dist.triangular(low=0, mode=1, high=3),
        dist.pert(low=0, mode=1, high=3),
        dist.categorical([2, 4], [0.25, 0.75]),
        dist.uniform(low=1, high=3), dist.logistic(mean=0, scale=1),
        dist.cauchy(mode=0, scale=1), dist.erlang(k=2, mean=3),
        dist.beta(a=2, b=3), dist.pert_mod(low=0, mode=1, high=3, weight=4),
        dist.rayleigh(scale=2), dist.bernoulli(p=0.4),
        dist.geometric(p=0.5), dist.binomial(n=5, p=0.4),
        dist.negative_binomial(successes=3, p=0.5),
        dist.pareto(shape=3, mode=2), dist.chi_squared(df=3),
        dist.f_dist(df1=4, df2=6), dist.student_t(df=4),
        dist.dice(low=1, high=6),
        dist.hyperexponential([1, 3], [0.5, 0.5]),
        dist.hypoexponential([1, 3]),
    ]


class Stream(cb.Model):
    value: cb.Input[float]
    count: cb.Param[int] = 100_000
    total: cb.Output[float] = 0.0

    @cb.process
    def consume(self):
        for i in range(self.count):
            self.total += self.value.next()


def measure(count, repeats):
    for i, source in enumerate(catalogue()):
        model = Stream()
        model.count = count
        model.value = source
        experiment = cb.Experiment(model, seed=634)
        first = experiment.run(workers=1, on_failure="raise")
        if i and first.meta.compile.misses:
            raise RuntimeError(f"{source.method} caused another compilation")
        expected = first[model].value.rows(0, 0)
        if expected.size != count or np.cumsum(expected)[-1] != first[model].total[0, 0]:
            raise RuntimeError(f"replay does not match the trial for {source.method}")

        native, replay = [], []
        for _ in range(repeats):
            result = experiment.run(workers=1, on_failure="raise")
            native.append(result.meta.native_wall_time * 1000)
            record = result[model].value
            start = perf_counter()
            values = record.rows(0, 0)
            replay.append((perf_counter() - start) * 1000)
            if result[model].total[0, 0] != first[model].total[0, 0]:
                raise RuntimeError(f"warm run changed {source.method}")
            np.testing.assert_array_equal(values, expected)
        yield {"case": source.method, "count": count, "native_ms": median(native),
               "replay_ms": median(replay), "sha256": sha256(expected.data).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--samples", type=int, default=3, help="fresh processes for each build")
    parser.add_argument("--baseline-python", help="previous Python to include in the comparison")
    parser.add_argument("--single", action="store_true", help="measure in this process only")
    args = parser.parse_args()
    if min(args.count, args.repeats, args.samples) < 1:
        parser.error("all counts must be positive")
    options = ["--single", "--count", str(args.count), "--repeats", str(args.repeats)]
    rows = (measure(args.count, args.repeats) if args.single else
            compare("benchmark.distributions", options, args.samples, args.baseline_python))
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
