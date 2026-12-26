"""Compare the original one-day depot and fixed-drive van with SimPy."""

import argparse
from functools import partial
from multiprocessing import get_context
from statistics import median
from time import perf_counter

import numpy as np
import simpy

import cimba as cb
from sklearn.linear_model import LinearRegression, LogisticRegression


# One row per day, in date order. Columns are morning and afternoon counts.
PARCEL_HISTORY = np.array([
    [110, 142], [82, 103], [125, 146], [97, 129], [118, 135], [90, 110],
    [135, 162], [100, 119], [80, 107], [115, 145], [130, 149], [95, 116],
    [102, 117], [87, 124], [116, 140], [121, 164], [96, 109], [112, 134],
    [130, 168], [93, 113], [105, 121], [120, 151], [88, 98], [108, 139],
])


def fit_parcel(history):
    train, validation = np.split(history, 2)
    model = LinearRegression().fit(train[:, :1], train[:, 1])
    errors = validation[:, 1] - model.predict(validation[:, :1])
    return model, errors


# Minutes after 14:00, delivery attempts, unsuccessful attempts
DELIVERY_HISTORY = np.array([
    [0, 100, 52], [60, 110, 49], [120, 105, 30], [180, 95, 22],
    [240, 120, 14], [300, 100, 9], [360, 90, 5],
])


def training_rows(history):
    minutes, attempts, misses = history.T
    arrivals = np.repeat(minutes, attempts)
    failed = np.concatenate([np.arange(n) < m for n, m in zip(attempts, misses)])
    return arrivals[:, None], failed


def fit_delivery(history):
    return LogisticRegression().fit(*training_rows(history))


# Keep the workloads used for the published timings as the tutorials evolve.
class Depot(cb.Model):
    morning: cb.Input[int] = cb.inputs.dist.dice(low=80, high=135, tag="morning")
    forecast: cb.Input[float]
    error: cb.Input[float]
    threshold: cb.Param[int] = 140

    booked: cb.Output[bool] = False
    overflow: cb.Output[int] = 0
    cost: cb.Output[float] = 0.0

    @cb.process
    def sort(self):
        cb.hold(4)  # Noon, four hours after opening
        expected = self.forecast.predict(self.morning.next())
        self.booked = expected > self.threshold

        cb.hold(4)  # End of the afternoon shift
        actual = round(expected + self.error.next())
        capacity = 180 if self.booked else 140
        self.overflow = max(0, actual - capacity)
        self.cost = 4.0 * self.overflow
        if self.booked:
            self.cost += 36.0


class Van(cb.Model):
    departure: cb.Param[int] = 0
    risk: cb.Input[float]
    draw: cb.Input[float] = cb.inputs.dist.uniform(tag="door")
    probabilities: cb.Array[float] = cb.Array(2)

    missed: cb.Output[int] = 0
    overtime: cb.Output[float] = 0.0
    cost: cb.Output[float] = 0.0

    @cb.process
    def deliver(self):
        cb.hold(self.departure)
        for stop in range(12):
            cb.hold(12)
            self.risk.predict_proba(self.probabilities, cb.now())
            if self.draw.next() < self.probabilities[1]:
                self.missed += 1
                cb.hold(2)
            else:
                cb.hold(6)
        self.overtime = max(0.0, cb.now() - 300)
        self.cost = 12.0 * self.missed + self.overtime


def fit_lightgbm(classification):
    import lightgbm as lgb
    import onnxruntime as ort

    if classification:
        x, y = training_rows(DELIVERY_HISTORY)
        domain = range(361)  # Arrival times in minutes after 14:00
    else:
        train, validation = np.split(PARCEL_HISTORY, 2)
        x, y = train[:, :1], train[:, 1]
        domain = range(80, 136)  # Possible morning volumes

    params = dict(objective="binary" if classification else "regression",
                  num_leaves=7, min_data_in_leaf=2, min_data_in_bin=1,
                  num_threads=1, verbosity=-1)
    model = lgb.train(params, lgb.Dataset(x.astype(float), label=y), num_boost_round=50)
    predict = partial(model.predict, num_threads=1)
    source = cb.inputs.sklearn(model)
    # Compare every possible feature value before timing. Binary Booster.predict
    # returns P(miss), the last column of the ONNX probability tensor.
    session = ort.InferenceSession(source._model.graph, providers=["CPUExecutionProvider"])
    rows = np.array(domain, dtype=np.float32)[:, None]
    name = session.get_inputs()[0].name
    actual = [session.run(None, {name: row[None, :]})[-1].flat[-1] for row in rows]
    np.testing.assert_allclose(actual, predict(rows), rtol=1e-6, atol=1e-7)
    errors = None if classification else validation[:, 1] - predict(validation[:, :1])
    return predict, source, errors


def positive_probability(model, row):
    return model.predict_proba(row)[:, 1]


def sort(env, predict, threshold, draws):
    morning, error = draws
    yield env.timeout(4)
    expected = predict([[morning]])[0]
    booked = expected > threshold
    yield env.timeout(4)
    overflow = max(0, round(expected + error) - (180 if booked else 140))
    return booked, overflow, 4 * overflow + 36 * booked


def deliver(env, predict, departure, draws):
    yield env.timeout(departure)
    missed = 0
    for draw in draws:
        yield env.timeout(12)
        risk = predict([[env.now]])[0]
        if draw < risk:
            missed += 1
            yield env.timeout(2)
        else:
            yield env.timeout(6)
    overtime = max(0, env.now - 300)
    return missed, overtime, 12 * missed + overtime


def simulate(chunk, *, process, predict):
    decision, rows = chunk
    results = []
    for draws in rows:
        env = simpy.Environment()
        trial = env.process(process(env, predict, decision, draws))
        results.append(env.run(until=trial))
    return np.asarray(results)


def measure(run, check, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = run()
        times.append(perf_counter() - start)
        check(result)
    return median(times)


def compare(process, args):
    n = args.replications
    if n is None:
        # Three decisions each. A depot predicts once per day, a van 12 times per route.
        n = 120_000 if process is sort else 10_000
    if args.lightgbm:
        predict, source, errors = fit_lightgbm(process is deliver)
    elif process is sort:
        model, errors = fit_parcel(PARCEL_HISTORY)
        predict, source = model.predict, cb.inputs.sklearn(model)
    else:
        model = fit_delivery(DELIVERY_HISTORY)
        predict = partial(positive_probability, model)
        source = cb.inputs.sklearn(model)

    if process is sort:
        system = Depot()
        system.forecast = source
        system.error = cb.inputs.generated(lambda rng, n: rng.choice(errors, size=n), length=1, tag="error")
        decisions = (130, 140, 150)
        system.threshold = cb.sweep(*decisions)
        outputs = ("booked", "overflow", "cost")
    else:
        system = Van()
        system.risk = source
        decisions = (0, 60, 120)
        system.departure = cb.sweep(*decisions)
        outputs = ("missed", "overtime", "cost")

    study = cb.Experiment(system, replications=n, seed=42)
    run = partial(study.run, on_failure="raise")
    reference = run(workers=1)[system]
    expected = np.stack([getattr(reference, field).values for field in outputs], axis=-1)
    # Replay the tagged inputs shared by all three decisions. SimPy pays no RNG cost.
    if process is sort:
        rows = [(int(reference.morning.prefix(0, i)[0]), float(reference.error.prefix(0, i)[0]))
                for i in range(n)]
    else:
        rows = [reference.draw.prefix(0, i).tolist() for i in range(n)]
    requests = len(decisions) * n * (1 if process is sort else 12)

    def check_native(result):
        assert result.meta.predictions.requests == requests
        for i, field in enumerate(outputs):
            np.testing.assert_array_equal(getattr(result[system], field).values, expected[..., i])

    def check_python(results):
        np.testing.assert_array_equal(np.concatenate(results).reshape(expected.shape), expected)

    simulate_chunk = partial(simulate, process=process, predict=predict)
    print(f"{process.__name__}: {requests} predictions, mean costs {expected[..., 2].mean(axis=1)}")
    for workers in args.workers:
        native = partial(run, workers=workers)
        check_native(native())
        cb_time = measure(native, check_native, args.repeats)
        size = max(1, n // (4 * workers))
        chunks = [(d, rows[i:i + size]) for d in decisions for i in range(0, n, size)]
        if workers == 1:
            simulate_chunk((decisions[0], rows[:10]))
            py_time = measure(lambda: list(map(simulate_chunk, chunks)), check_python, args.repeats)
        else:
            with get_context("spawn").Pool(workers) as pool:
                batch = partial(pool.map, simulate_chunk, chunks, chunksize=1)
                check_python(batch())  # Start workers and warm up sklearn outside the timer.
                py_time = measure(batch, check_python, args.repeats)
        print(f"{workers:2} workers: PyCimba {cb_time*1000:.2f} ms, "
              f"SimPy {py_time*1000:.2f} ms, speedup {py_time/cb_time:.1f}x", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lightgbm", action="store_true", help="use 50-tree LightGBM models")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--example", choices=("parcel", "delivery"), help="run just one example")
    parser.add_argument("--replications", type=int,
                        help="override trials per decision (parcel 120000, delivery 10000)")
    parser.add_argument("--repeats", type=int, default=3)
    options = parser.parse_args()
    if options.replications is not None and options.replications < 1:
        parser.error("--replications must be positive")
    if options.example in (None, "parcel"):
        compare(sort, options)
    if options.example in (None, "delivery"):
        compare(deliver, options)
