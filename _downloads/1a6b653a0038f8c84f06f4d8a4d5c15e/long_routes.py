"""Measure repeated delivery routes with live ONNX inference or a finite lookup table."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np

import cimba as cb
from benchmark.sklearn_tutorials import fit_lightgbm


class Routes(cb.Model):
    days: cb.Param[int] = 168
    draw: cb.Input[float] = cb.inputs.dist.uniform(tag="door")
    missed: cb.Output[int] = 0
    overtime: cb.Output[float] = 0.0

    @cb.process
    def deliver(self):
        for day in range(self.days):
            start = day * 1440
            cb.hold(start + 120 - cb.now())
            for stop in range(12):
                cb.hold(12)
                if self.draw.next() < self.risk(int(cb.now() - start)):
                    self.missed += 1
                    cb.hold(2)
                else:
                    cb.hold(6)
            self.overtime += max(0.0, cb.now() - start - 300)


class Live(Routes):
    predictor: cb.Input[float]
    probabilities: cb.Array[float] = cb.Array(2)

    @cb.function
    def risk(self, minute: int) -> float:
        self.predictor.predict_proba(self.probabilities, minute)
        return self.probabilities[1]


class Lookup(Routes):
    table: cb.Array[float] = cb.Array(361)

    @cb.function
    def risk(self, minute: int) -> float:
        return self.table[minute]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--replications", type=int, default=1024)
    parser.add_argument("--days", type=int, default=168)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    predict, source, _ = fit_lightgbm(True)
    live = Live()
    live.predictor = source
    lookup = Lookup()
    lookup.table = cb.Array(predict(np.arange(361)[:, None]).tolist())
    calls = args.replications * args.days * 12
    expected = None
    for model in (live, lookup):
        model.days = args.days
        study = cb.Experiment(model, replications=args.replications, seed=42)
        for workers in args.workers:
            times = []
            for _ in range(args.repeats + 1):
                start = perf_counter()
                result = study.run(workers=workers, on_failure="raise")
                times.append(perf_counter() - start)
                days = result[model]
                actual = np.stack([days.missed.values, days.overtime.values])
                if expected is None:
                    expected = actual
                np.testing.assert_array_equal(actual, expected)
                if model is live:
                    assert result.meta.predictions.requests == calls
            elapsed = median(times[1:])
            print(f"{type(model).__name__} {workers} workers: {elapsed*1000:.2f} ms, "
                  f"{calls/elapsed:,.0f} stops/s", flush=True)


if __name__ == "__main__":
    main()
