# PyCimba

PyCimba runs discrete-event simulations written as Python classes. Numba
compiles the model methods, and the native Cimba engine runs independent
trials in parallel. You can reuse the same compiled classes with different
parameters, distributions, recorded traces, bootstrap samples or fitted inputs.

PyCimba requires Python 3.10 or newer and Numba 0.68 or newer. Wheels for
Linux x86_64 and aarch64, Windows AMD64, and macOS arm64 include the native
engine. Numba 0.68 wheels require glibc 2.27 or newer on Linux and macOS 12
or newer on Apple Silicon.

```bash
pip install cimba                       # core: models, experiments, inputs
pip install "cimba[analysis,optimize]"  # + statistics, input fitting, optimization
```

The core depends only on Numba and typing_extensions. The `analysis` extra
(SciPy, statsmodels) adds `cimba.analysis`, `inputs.fit` and the AR/seasonal
fitted sources. The `optimize` extra (SciPy) adds `cimba.Optimization`. Use
`cimba[all]` to get everything, including matplotlib for plotting.

## A queue model

Install the `analysis` extra with `pip install "cimba[analysis]"` to run this example.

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
print(cb.analysis.summary(results[model].mean_queue))
```

To replay observed arrival gaps, assign `model.interarrival = inputs.trace(gaps)`. To resample them, assign `inputs.bootstrap.stationary(gaps, mean_block=7)`. The process code and compiled class stay the same. Input sources are independent streams, and results record their provenance and consumption.

See the [documentation](https://fbarrca.github.io/cimba_python/),
[standalone tutorials](https://github.com/FBarrca/cimba_python/blob/master/tutorial/README.md),
[compilation and execution benchmarks](https://github.com/FBarrca/cimba_python/blob/master/benchmark/README.md),
[release notes](https://github.com/FBarrca/cimba_python/blob/master/RELEASE_NOTES.md)
and [0.6 to 0.7 migration guide](https://github.com/FBarrca/cimba_python/blob/master/MIGRATION.md).

## Development

```bash
git submodule update --init --recursive
uv sync --locked
uv run pytest
```

The Cimba C library is an unchanged submodule. Cimba Python uses the
Apache-2.0 license. See [LICENSE](https://github.com/FBarrca/cimba_python/blob/master/LICENSE)
and [NOTICE](https://github.com/FBarrca/cimba_python/blob/master/NOTICE).
