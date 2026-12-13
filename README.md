# PyCimba

PyCimba runs discrete-event simulations written as Python classes. Numba
compiles the model methods, and the native Cimba engine runs independent
trials in parallel. You can reuse the same compiled classes with different
parameters, distributions, recorded traces, bootstrap samples or externally
generated scenarios.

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
While 0.12 is in development, you can [build from source](#development).

```bash
pip install pycimba                 # models, inputs, experiments and sample statistics
pip install "pycimba[stats]"        # optional Student's t intervals
pip install "pycimba[optimize]"     # optimization and intervals
```

The core depends only on Numba and typing_extensions. Numba supplies NumPy.
Both `stats` and `optimize` install SciPy. The legacy `analysis` extra also
installs statsmodels through 0.12. See the [migration guide](MIGRATION.md)
for the transition away from `cb.analysis`.

## A queue model

```python
import cimba as cb
from cimba import inputs


class MM1(cb.Model):
    interarrival: cb.Input[float] = inputs.dist.exponential(mean=1 / 0.75)
    service_time: cb.Input[float] = inputs.dist.exponential(mean=1)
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
    inputs.dist.exponential(mean=1 / 0.75),
    inputs.dist.exponential(mean=1 / 0.80),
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
For raw array operations use `np.asarray(queue)` or NumPy functions directly.

## Input sources in 0.12 (in development)

To replay observed arrival gaps, assign `model.interarrival = inputs.trace(gaps)`.
To resample them, assign `inputs.bootstrap.stationary(gaps, mean_block=7)`.
The process code and compiled class stay the same. Results record input
provenance and consumption.

Use `cb.Input[T]` for a sequence, `cb.Series[T]` for a time bucket, and
`cb.IndexedInput[T]` for a value that belongs to a case even if policies
serve the cases in different orders. All three accept traces, native
distributions, empirical resamples and external generators.

```python
import cimba as cb
from cimba import inputs


class Work:
    def generate(self, rng, length):
        return rng.gamma(shape=2.0, scale=1.5, size=length)


class Jobs(cb.Model):
    work: cb.IndexedInput[float] = cb.IndexedInput(size=100)
    total: cb.Output[float] = 0.0

    @cb.process
    def run(self):
        for case in range(100):
            self.total += self.work[case]


jobs = Jobs()
jobs.work = inputs.generated(Work(), tag="jobs", record=True)
out = cb.Experiment(jobs, replications=10, seed=7).run()[jobs]
jobs.work = out.work.realization(0, 3)  # reuse the observed prefix as a trace
```

For known distributions, `inputs.dist.gamma(shape=2, scale=1.5)` draws directly
in the native trial. The [scenario tutorial](tutorial/input_scenarios.py) shows
how to generate related series together and batch across replications.
Run `python -m tutorial.input_scenarios` with the core install. Add `--fitting`
to try the external modeling examples with SciPy and statsmodels installed.

Two logistics tutorials use statsmodels and `cb.inputs.generated` to
sample four-week demand paths. Both report 95% confidence intervals
for mean monthly costs and paired cost differences.

- [Inventory replenishment with demand forecasts](tutorial/forecasting.py)
  compares three rules for expediting a delivery over 100,000 simulated months.
- [Vehicle positioning with joint demand forecasts](tutorial/joint_forecasting.py)
  uses 10,000 months per experiment to estimate how often two depots
  need the same van and how that affects where to base it.

```bash
uv run python -m tutorial.forecasting
uv run python -m tutorial.joint_forecasting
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

PyCimba uses the Apache-2.0 license. See
[LICENSE](https://github.com/FBarrca/cimba_python/blob/master/LICENSE)
and [NOTICE](https://github.com/FBarrca/cimba_python/blob/master/NOTICE).
