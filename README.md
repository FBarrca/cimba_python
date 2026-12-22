# PyCimba

PyCimba is an object-oriented discrete-event simulation library for Python.
You build models with familiar Python tools and run them as native code,
avoiding interpreter overhead at each event. After compilation, PyCimba
can run simulations more than an order of magnitude faster than SimPy.

Designed for practical decision intelligence, PyCimba combines Monte Carlo
simulation and simulation optimization with predictions and forecasts for practical Sequential Decision Analytics.

## Installation

[Install PyCimba](https://fbarrca.github.io/cimba_python/installation.html) with Python 3.10 or newer.

```bash
pip install pycimba
```

For predictions, run `pip install "pycimba[sklearn]"`. Add `lightgbm`
to the command if you use LightGBM. To [plan with Pyomo models inside a
simulation](https://fbarrca.github.io/cimba_python/tutorial/production_planning.html),
run `pip install "pycimba[highs]"`.

## An M/M/1 queue

Customers arrive at a rate of 0.75 per minute. A single server takes one
minute on average to serve each customer. How many customers are waiting
in the queue, excluding the one in service?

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
    window=cb.Window(warmup=100, duration=1_000_000), seed=123,
).run()
average = results[model].mean_queue.mean()[0]
print(f"Mean queue length = {average:.2f}")
```

## Benchmarks against SimPy

These are median times over three warm runs with 16 workers on an AMD
Ryzen 7 9700X. Both implementations used the same random draws and gave
matching results for every trial.

| Workload | PyCimba | SimPy | Speedup |
| --- | ---: | ---: | ---: |
| M/M/1 queue above, 100 trials | 1.18 s | 29.18 s | **24.8×** |
| Parcel forecast, 360,000 scikit-learn predictions | 112.14 ms | 2,230.97 ms | **19.9×** |
| Parcel forecast, 360,000 LightGBM predictions | 114.67 ms | 1,609.92 ms | **14.0×** |
| Delivery classifier, 360,000 scikit-learn predictions | 49.05 ms | 2,498.35 ms | **50.9×** |
| Delivery classifier, 360,000 LightGBM predictions | 75.78 ms | 1,196.46 ms | **15.8×** |

The prediction timings include inference. PyCimba runs the converted model
in native code and SimPy calls the fitted Python estimator. See the
[benchmark setup and first-run timings](https://github.com/FBarrca/cimba_python/blob/master/benchmark/README.md#mm1-queue-against-simpy).

[Quickstart](https://fbarrca.github.io/cimba_python/quickstart.html) ·
[Documentation](https://fbarrca.github.io/cimba_python/) ·
[Examples](https://github.com/FBarrca/cimba_python/tree/master/tutorial)

## Project and license

PyCimba is an independent project. Its wheels bundle
[Cimba](https://github.com/ambonvik/cimba), a C library written by Asbjørn M. Bonvik.
PyCimba is not affiliated with or endorsed by Bonvik or the Cimba project.

PyCimba uses the PolyForm Noncommercial License 1.0.0. The bundled Cimba
C library remains under Apache 2.0. See
[LICENSE](https://github.com/FBarrca/cimba_python/blob/master/LICENSE)
and [NOTICE](https://github.com/FBarrca/cimba_python/blob/master/NOTICE).
