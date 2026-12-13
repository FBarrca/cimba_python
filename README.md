# PyCimba

PyCimba runs discrete-event simulations written as Python classes. Numba
compiles the model methods, and the native Cimba engine runs independent
trials in parallel. You can reuse the same compiled classes with different
parameters, distributions, recorded traces, generated scenarios or fitted predictors.

**PyCimba is an independent project.** Its wheels bundle
[Cimba](https://github.com/ambonvik/cimba), a C library written by Asbjørn M. Bonvik.
PyCimba is not affiliated with or endorsed by Bonvik or the Cimba project.

## Installation

PyCimba requires Python 3.10 or newer and Numba 0.68 or newer. Wheels for
Linux x86_64 and aarch64, Windows AMD64, and macOS arm64 include the native
engine. Numba 0.68 wheels require glibc 2.27 or newer on Linux and macOS 12
or newer on Apple Silicon.

Starting with 0.12, install `pycimba` and keep using `import cimba as cb`.
If you're upgrading from the old `cimba` distribution, follow the
[migration guide](https://github.com/FBarrca/cimba_python/blob/master/MIGRATION.md#package-name).
The [0.12.0.dev1 prerelease](https://github.com/FBarrca/cimba_python/releases/tag/0.12.0.dev1)
is distributed through GitHub only. Download the wheel for your platform
and run `python -m pip install path/to/downloaded.whl`, or
[build from source](#development).

For a PyPI release, choose the installation that fits your model.

```bash
pip install pycimba                 # models, inputs, experiments and sample statistics
pip install "pycimba[stats]"        # optional Student's t intervals
pip install "pycimba[optimize]"     # optimization and intervals
pip install "pycimba[sklearn]"      # train and run scikit-learn models
```

The core depends only on Numba and typing_extensions. Numba supplies NumPy.
Both `stats` and `optimize` install SciPy. The legacy `analysis` extra also
installs statsmodels through 0.12. See the [migration guide](MIGRATION.md)
for the transition away from `cb.analysis`.

## A queue model

```python
import cimba as cb


class MM1(cb.Model):
    interarrival: cb.Input[float] = cb.inputs.dist.exponential(mean=1 / 0.75)
    service_time: cb.Input[float] = cb.inputs.dist.exponential(mean=1)
    queue: cb.Container
    mean_queue: cb.Output[float]

    @cb.process
    def arrivals(self):
        while True:
            cb.hold(self.interarrival.next())
            self.queue.put(1)

    @cb.process
    def server(self):
        while True:
            self.queue.get(1)
            cb.hold(self.service_time.next())

    @cb.on_end
    def measure(self):
        self.mean_queue = self.queue.mean_level()


model = MM1()
results = cb.Experiment(
    model, replications=100,
    window=cb.Window(warmup=100, duration=1000), seed=123,
).run()
queue = results[model].mean_queue
print(queue.summary())
print(queue.quantile(0.95))
```

## Statistics across replications

Each output is a `Samples` matrix with a row per design point. Compare two
arrival rates using the same seeds for corresponding replications.

```python
model.interarrival = cb.sweep(
    cb.inputs.dist.exponential(mean=1 / 0.75),
    cb.inputs.dist.exponential(mean=1 / 0.80),
)
results = cb.Experiment(
    model, replications=100,
    window=cb.Window(warmup=100, duration=1000), seed=123,
).run()
queue = results[model].mean_queue
print(queue.mean(), queue.std(), queue.quantile(0.95))
summary = queue.summary()
print(summary.count, summary.mean, summary.std, summary.standard_error)
change = queue.compare(a=0, b=1)
print(change.count, change.difference, change.standard_error)
```

The methods omit failed and non-finite observations. `std()` uses the sample
standard deviation. `compare` averages `b - a` over replications valid at both
points. With SciPy installed, `summary.confidence_interval(0.95)` and
`change.confidence_interval(0.95)` return lower and upper Student's t bounds.

**Passing any argument to `mean()` or `std()` selects NumPy's rules.**
`queue.mean()` returns one finite mean per design point.
`queue.mean(dtype=float)` averages the entire matrix and returns `nan` if
any trial failed. Use `queue.mean().astype(dtype)` to cast the per-point means.

## Input sources in 0.12 (in development)

An **input** is a field your process reads. A **source** supplies its values.
The [inputs guide](docs/concepts/inputs.rst) uses the same two trips to
show when to choose each source.

| Source | When to use it |
| --- | --- |
| `cb.inputs.dist.poisson(mean=14)` | Draw from a distribution during the trial. |
| `cb.inputs.trace(history)` | Replay one fixed path in every replication. |
| `cb.inputs.generated(demand)` | Prepare a path per replication with a Python function. |
| `cb.inputs.sklearn(fitted)` | Predict from current features with scikit-learn or LightGBM. |

Choose a field by how the process reads a value.

| What determines the value? | Field | Read in a process |
| --- | --- | --- |
| Order of draws | `cb.Input[T]` | `gaps.next()` or `gaps.fill(array)` |
| Simulation time | `cb.Series[T]` | `demand.now()` or `demand.at(t)` |
| Case ID | `cb.IndexedInput[T]` | `work[case_id]` |
| Current features | `cb.Input[T]` | `duration.predict(distance, cb.now())` |

### Replay a week or sample a new one

The shop reads demand once per day. Compare last week's actual orders
with weeks generated by sampling those observations with replacement.

```python
import cimba as cb


class Shop(cb.Model):
    demand: cb.Series[float] = cb.Series(step=1)
    total: cb.Output[float] = 0.0

    @cb.process
    def sell(self):
        for day in range(7):
            self.total += self.demand.now()
            cb.hold(1)


history = [14, 11, 12, 9, 15, 20, 17]


def demand(rng, n):
    return rng.choice(history, size=n)


shop = Shop()
shop.demand = cb.sweep(cb.inputs.trace(history), cb.inputs.generated(demand))
study = cb.Experiment(shop, window=cb.Window(duration=7), replications=4, seed=1)
totals = study.run()[shop].total
print(totals[0])  # [98. 98. 98. 98.]
print(totals[1])  # Four resampled weeks
```

The seven-day window supplies `n`. PyCimba passes a seeded NumPy generator
as `rng`. For a sequence or an unbounded series, give `generated` an explicit
`length=`. See the [source reference](docs/reference/inputs.rst) for options.

**Breaking change in 0.12.** The built-in fitting and bootstrap helpers
have been removed. See the [migration guide](MIGRATION.md#input-helpers-removed-in-012)
for replacements and [external recipes](docs/guides/input_models.rst).

### Keeping a value with each case

Use an indexed input when the work belongs to the job even if a policy
changes the service order. This example generates one value per job.

```python
import cimba as cb


class Jobs(cb.Model):
    work: cb.IndexedInput[float] = cb.IndexedInput(size=100)
    total: cb.Output[float] = 0.0

    @cb.process
    def run(self):
        for case in range(100):
            self.total += self.work[case]


jobs = Jobs()
jobs.work = cb.inputs.dist.gamma(shape=2, scale=1.5)
out = cb.Experiment(jobs, replications=10, seed=7).run()[jobs]
jobs.work = out.work.realization(0, 3)  # reuse the observed prefix as a trace
```

For paths produced by your own code, use `cb.inputs.generated(generator)`.
The [scenario tutorial](tutorial/input_scenarios.py) shows how to generate
related series together and batch across replications.
Run `python -m tutorial.input_scenarios` with the core install. Add `--fitting`
to try the external modeling examples with SciPy and statsmodels installed.

### Predicting from the current state

| Prediction | Call | Result |
| --- | --- | --- |
| One value | `duration.predict(*features)` | Returns a scalar |
| Several values together | `forecast.predict_into(array, *features)` | Writes one vector into `array` |
| Class probabilities | `risk.predict_proba(array, *features)` | Writes one float per class |

Use **`cb.inputs.sklearn(fitted)` for both scikit-learn and LightGBM**.
Install `pycimba[sklearn]` and, for LightGBM, install `lightgbm` too.
Pass a fitted regressor, classifier, pipeline or LightGBM `Booster`.
PyCimba converts the fitted model once.

The process supplies the features when it asks for a prediction.
For example, the first trip determines when a van can start its next
trip. Each worker uses the departure time reached in its own trial.

```python
import numpy as np
from sklearn.linear_model import LinearRegression

import cimba as cb

# Past trips: distance in km, departure in minutes after 07:00, duration.
X = np.array([[8, 0], [18, 0], [10, 45], [16, 30], [18, 50], [8, 55], [10, 0], [16, 60]])
y = np.array([27, 52, 50, 55, 63, 53, 42, 63])
fitted = LinearRegression().fit(X, y)


class Van(cb.Model):
    duration: cb.Input[float]
    error: cb.Input[float]
    finished: cb.Output[float]

    @cb.process
    def deliver(self):
        # The second departure depends on how long the first trip took.
        cb.hold(self.duration.predict(18, cb.now()) + self.error.next())
        cb.hold(self.duration.predict(8, cb.now()) + self.error.next())
        self.finished = cb.now()


van = Van()
van.duration = cb.inputs.sklearn(fitted)
errors = y - fitted.predict(X)
van.error = cb.inputs.generated(lambda rng, n: rng.choice(errors, size=n), length=2)
study = cb.Experiment(van, replications=1_000, seed=7)
print(study.run()[van].finished.mean())
```

The regression predicts the expected duration. Adding resampled residuals
keeps the variation between trips. Without it, waiting times and late
arrivals would be understated.

- Features are positional and must follow the training columns. Pass a
  `cb.Array` to send its elements in order, for example a row of lags.
- `forecast.predict_into(week, orders, yesterday)` makes one seven-day
  forecast when `week` holds seven values. A sequence's `fill(week)`
  makes seven successive draws.
- Bind a classifier with `cb.inputs.sklearn(classifier)` and call
  `self.risk.predict_proba(self.probabilities, distance, cb.now())` with
  `risk: cb.Input[float]` and `probabilities: cb.Array[float]`. Allocate
  one entry per class in `classifier.classes_` order.
- `cb.inputs.sklearn` uses float32 features. Check predictions near decision
  thresholds after conversion.

For a small formula, use a compiled `@cb.function`.

With `record=True` the results keep every request's time, features and
prediction. A recorded realization replays without the fitted model and fails
if the simulation asks for anything different. See the
[dispatch tutorial](docs/tutorial/dispatch_forecast.rst),
[scikit-learn and LightGBM guide](docs/concepts/predictions.rst) and
[prediction benchmarks](benchmark/README.md).

Seven logistics tutorials compare policies using 95% confidence
intervals for mean costs and paired cost differences.

- [Inventory replenishment with demand forecasts](tutorial/forecasting.py)
  compares three rules for expediting a delivery over 100,000 simulated months.
- [Vehicle positioning with joint demand forecasts](tutorial/joint_forecasting.py)
  uses 10,000 months per experiment to estimate how often two depots
  need the same van and how that affects where to base it.
- [Dispatch order and delivery times](tutorial/dispatch_forecast.py)
  predicts each trip's duration at departure with a fitted
  scikit-learn model and compares the two orders.
- [Updating a replenishment forecast](tutorial/rolling_forecast.py)
  trains a random forest with skforecast and passes `forecaster.estimator`
  to `cb.inputs.sklearn` to predict tomorrow's orders in each trial.
- [Accepting rush jobs with a late-delivery classifier](tutorial/rush_orders.py)
  scores each arrival with a fitted classifier and replays a recorded day.
- [Forecasting afternoon parcel volume](tutorial/parcel_forecast.py) trains a
  scikit-learn regressor and samples forecast errors to compare staffing rules.
- [Classifying delivery attempts](tutorial/delivery_classifier.py) samples outcomes
  from a scikit-learn classifier to compare van departure times.

```bash
uv run python -m tutorial.forecasting
uv run python -m tutorial.joint_forecasting
uv run --extra sklearn python -m tutorial.dispatch_forecast
uv run --extra sklearn python -m tutorial.rolling_forecast
uv run --extra sklearn python -m tutorial.rush_orders
uv run --extra sklearn python -m tutorial.parcel_forecast
uv run --extra sklearn python -m tutorial.delivery_classifier
```

See the [documentation](https://fbarrca.github.io/cimba_python/),
[standalone tutorials](https://github.com/FBarrca/cimba_python/blob/master/tutorial/README.md),
[compilation and execution benchmarks](https://github.com/FBarrca/cimba_python/blob/master/benchmark/README.md),
[release notes](https://github.com/FBarrca/cimba_python/blob/master/RELEASE_NOTES.md)
and [migration guide](https://github.com/FBarrca/cimba_python/blob/master/MIGRATION.md).

## Development

```bash
git submodule update --init --recursive
uv sync --locked
uv run pytest
```

PyCimba uses the PolyForm Noncommercial License 1.0.0. The bundled Cimba
C library remains under Apache 2.0. See
[LICENSE](https://github.com/FBarrca/cimba_python/blob/master/LICENSE)
and [NOTICE](https://github.com/FBarrca/cimba_python/blob/master/NOTICE).
