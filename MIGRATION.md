# Migrating from 0.12 to 0.13

- **The analysis namespace is gone.** `cimba.analysis` and the `analysis`
  extra were deprecated in 0.12. Importing the module now raises an
  `ImportError`. Use the replacements under
  [simulation statistics](#simulation-statistics) and drop the extra from
  your dependencies. If you relied on it for statsmodels, install
  statsmodels directly.
- **Integers in compiled code are signed.** Levels, lengths, capacities and
  integer draws from `cb.random` were `uint64` and are now `int64`. You can drop
  conversions such as `int(self.stock.level())`. Check code that relied on
  unsigned arithmetic, or on a mix of the two becoming a float. The
  [release notes](RELEASE_NOTES.md) list every affected call.
- **The native ABI is 11.** Rebuild PyCimba if you install it from source.

# Migrating from 0.11 to 0.12

## Package name

Starting with 0.12, install `pycimba` and keep using `import cimba as cb`.
Replace `cimba` with `pycimba` in your dependencies, including extras such as
`pycimba[stats]`. Both distributions install the same `cimba` module, so
remove the old distribution before installing PyCimba in the same environment.

```bash
python -m pip uninstall cimba
python -m pip install pycimba
```

For version checks, use `importlib.metadata.version("pycimba")` or
`cb.__version__`. `cb.engine_version()` reports the bundled C library's version.

## Simulation statistics

The `cb.analysis` namespace was deprecated in 0.12 and removed in 0.13.
For `cost = results[model].cost`, use the following replacements.

| 0.11 | 0.12 |
| --- | --- |
| `cb.analysis.summary(cost).mean` | `cost.mean()` |
| `cb.analysis.summary(cost).std` | `cost.std()` |
| `cb.analysis.summary(cost).n` | `cost.summary().count` |
| `s.lower, s.upper` from `analysis.summary(cost, confidence=.95)` | `cost.summary().confidence_interval(.95)` |
| `cb.analysis.compare(cost, a=0, b=1)` | `change = cost.compare(a=0, b=1)` |
| `change.n` and `change.lower, change.upper` | `change.count` and `change.confidence_interval(.95)` |
| `check_input`, `InputCheck` and `JointInputCheck` | Analyze recorded inputs externally, as in [job_correlation](tutorial/input_scenarios.py) |

`cost.summary()` returns `count`, `mean`, `std` and `standard_error` per point.
`cost.quantile(.95)` gives each point's empirical 95th percentile.
Only finite replications contribute. `change.difference` averages `b - a`
within valid pairs, including a single pair. Sample deviation, standard error
and interval bounds need at least two observations. Unavailable values are NaN.
Use `cb.Samples(array)` for a derived two-dimensional metric. NumPy functions
like `np.mean(cost)` keep their usual axis and missing-value behavior.

Summary and comparison methods run with the core install. For exact Student's t
intervals, install `pycimba[stats]` or use the SciPy supplied by `pycimba[optimize]`.
SciPy loads when an interval is requested.

## Exporting and rerunning trials

`results.to_table()` names each output by its full instance path from
`experiment.describe()`. Replace `Depot.stock` with paths such as
`network.east.stock` and `network.west.stock`. Previously one depot could
overwrite the other's column. Object access such as `results[depot].stock`
is unchanged.

`experiment.only()` accepts flat integer indices, `(point, replication)`
pairs and records from `results.failures()`. Tables and failure reports
keep the original coordinates. The arrays still have one row per selected
trial and one column.

## Input sources

Keep using `cb.Input[T]` for a sequence and `cb.Series[T]` for a time series.
Use `cb.IndexedInput[T] = cb.IndexedInput(size=n)` and `self.work[case_id]`
when service order can change but work belongs to the case. Dense IDs start at
zero. Traces, distributions and generators bind to all
three field kinds. Source changes reuse compiled classes.

Use `inputs.trace(history)` for the same observations in every replication.
Fit models and resample externally. Pass a function `draw(rng, n)` directly to
`inputs.generated(draw)` for replication-specific paths. Existing objects
with `generate(rng, length)` or `generate_batch(rngs, length)` still work. For related series supply `columns=("a", "b")`
and return time-by-column arrays, with a leading replication axis for batches.
A finite series window or an indexed size can supply the length.

When a prediction depends on the state reached during the trial, install
`pycimba[sklearn]` and bind a fitted model to an existing `cb.Input[float]`
with `model.duration = cb.inputs.sklearn(fitted)`. This works for
scikit-learn and LightGBM, including fitted pipelines and native LightGBM
boosters. Install `lightgbm` separately to train with it. For class probabilities use
`cb.inputs.sklearn(classifier)` and call
`self.risk.predict_proba(self.probabilities, *features)`. Declare `risk` as
`cb.Input[float]` and `probabilities` as `cb.Array[float]`. Integer and
Boolean probability storage now fails at compilation.
Calling `self.duration.predict(km, stops, cb.now())` evaluates a scalar
prediction on the worker. Use `self.forecast.predict_into(array, *features)`
for a vector. A `cb.Array` can also be passed as features. Keep the feature order and
check predictions near decision thresholds. Create a new input after
refitting. Keep random errors in a separate input. See the
[prediction examples](docs/guides/custom_sources.rst).

For observed series, `cb.Series(step=1, available_after=0.5)` prevents
reading a day's value before midday. Existing series remain unrestricted.
See the [rolling forecast example](tutorial/rolling_forecast.py) for how
to bind a fitted skforecast estimator and supply lags from each trial.
Recording is opt-in. Replaying a recorded realization checks each request,
so keep the estimator bound for policies that change the features.

### Upgrading prediction sources from 0.12.0.dev1

Replace `cb.inputs.onnx(graph)` with `cb.inputs.sklearn(fitted)`, passing
the original fitted estimator, pipeline or LightGBM booster. A saved
`.onnx` file, graph object or serialized bytes alone are no longer sufficient.
PyCimba handles conversion and output selection internally. The source's
`onnx_bytes` and `output` attributes have been removed.

Source descriptions now report `method="sklearn"` for both libraries
and omit the graph's `output` name. The `sha256` fingerprint is still
available for comparing converted models.

### Prediction calls and recordings

Keep `next()` for a single draw and `fill(array)` for successive draws.
The 0.12.0.dev1 prediction forms with features still work without warnings.
When updating a model, use the method that describes the requested result.

| Earlier prediction call | Preferred call | `InputRequest.operation` |
| --- | --- | --- |
| `next(*features)` | `predict(*features)` | `"predict"` |
| `fill(array, *features)` | `predict_into(array, *features)` | `"predict_into"` |
| `predict_proba(array, *features)` | Unchanged | `"predict_proba"` |

Both spellings in each row produce the same recording. Update filters that
checked for `"next"` or `"fill"`. A vector request and a probability request
remain distinct even when their arrays have the same size.

Rebuild the native runtime when upgrading from source to match ABI 10.
Regenerate prediction recordings made with 0.12.0.dev1. Those recordings
lack the probability flag and output element type that replay now checks.

### Input helpers removed in 0.12

**Breaking change.** PyCimba 0.12 removes `inputs.bootstrap`, `inputs.fit`,
`inputs.FitResult` and `inputs.fitted`. Remove imports of these names and
fit models in application code. Existing fitted estimators can still be
bound with `inputs.sklearn` for predictions during a trial.

| Old API | Replacement in [the runnable examples](tutorial/input_scenarios.py) |
| --- | --- |
| `inputs.bootstrap.iid(history)` | `inputs.generated(lambda rng, n: rng.choice(history, size=n))` |
| `inputs.bootstrap.stationary`, `stationary_indices` | Draw circular blocks in [stationary](tutorial/multi_echelon_inventory.py) |
| `inputs.bootstrap.joint` | Draw whole rows with that function and pass `columns=("a", "b")` to `generated` |
| `inputs.fit`, `FitResult` | Fit externally, then use `inputs.dist.*` as in `gamma_service` |
| `inputs.fitted.residual` | `Forecast` or `seasonal` with resampled errors |
| `inputs.fitted.sieve` | `Autoregression` with resampled innovations |
| `inputs.fitted.wild` | `Wild` with random signs on in-sample residuals |
| `inputs.bootstrap.moving_block`, `circular_block` | `Blocks` with the appropriate `circular` flag |
| `inputs.bootstrap.intermittent`, `inputs.fitted.intermittent` | `Intermittent` with an explicit occurrence model |

These recipes illustrate alternatives. Validate the changed modeling assumptions
for your data. For sequential inputs and unbounded series, pass `length=1024`
to match the legacy starting size. Generated paths fail on exhaustion by
default. To keep automatic growth for prefix-stable samplers, pass
`prefix_stable=True, on_exhausted="extend"` and preserve any `max_length`.
To reproduce old joint draws with the same sampler and column order, pass
the old panel's `tag` explicitly. The new default uses the first bound field.
Keep history fixed and include a data version in `metadata`. See the
[external recipes](docs/guides/input_models.rst).

- Tags must be nonblank strings. Use `None` for the default stream. Export old
  runs using an empty distribution tag as traces if exact values matter.
- `record.rows(p, r)` keeps returning a trace's complete array. Use
  `record.prefix(p, r)` for values through the furthest position read, including
  skipped positions and wraps. Bind `record.realization(p, r)` to replay that
  prefix. `record=True` on `generated` retains the actual rows.
- Finite series windows supply the generated horizon. Extension uses `max_length`
  or a default ceiling of at least 1,048,576 positions per column. The six-retry
  limit is gone. An exhausted spawned input grows only its own binding.
- `end_trial` stops the caller even in scheduled callbacks and lifecycle hooks.
  Remaining end hooks run. Invalid field access and malformed numeric arrays
  now fail before a trial can use them.
- Distribution checks in `cb.analysis.check_input` use the native sampler
  and stream tag. This changes their seeded diagnostic samples. Trial draws
  stay the same.

# Migrating from 0.6 to 0.7

Version 0.7 replaces the Python modeling core. The Cimba engine submodule is unchanged. The old `cimba.sim` and `cimba.bootstrap` imports raise an error so a mixed model cannot run accidentally.

## The model and its inputs

| 0.6 | 0.7 |
| --- | --- |
| `import cimba.sim as sim` | `import cimba as cb` |
| `sim.Model`, `Component`, `Struct`, spawnable process descriptors | `cb.Model` for static and dynamic instances; `cb.spawn(ModelClass, ...)` inside processes |
| `Trace` declaration and a manual cursor | `Input[T]` with `.next()`; `Series[T]` with `.now()` or `.at(t)` |
| `random.*` for arrivals, services, demand, or delays | Declare an input and bind an `inputs.dist.*` source |
| `cimba.random` for routing and other model-internal choices | Still available; uses the trial default stream |
| `cimba.bootstrap.*(data, length=...)` returning a callable | For 0.12 use `inputs.generated(draw, length=...)` |
| `trace_rng_name` and implicit joint RNG sharing | For 0.12 use `tag=` and `inputs.generated(draw, columns=names)[key]` |
| Trace arrays or generators passed by field name to `experiment(...)` | Assign a source on the model object before constructing `Experiment` |
| External `trial_seeds` and trial-row generation | Built-in seeds and chunked generation; inspect `results[model].input.rows(point, replication)` |
| Exhaustion tripwire output | Explicit `on_exhausted`: trace `fail`, `wrap`, or `end_trial`; generated paths require explicit opt-in to extend in 0.12 |
| Traces used as fixed lookup tables | Plain constants or `Param[T]` on each model instance |

Class declarations now use typed `Param[T]` and `Output[T]`, and plain annotated `T` for per-trial values. Give each plain field its initial value on the class or instance. Use `Ref[ModelType]` and typed lists for links. Use `Container` for a counted level, `Store[T]` or `PriorityStore[T]` for values and model handles, and `Resource(capacity=n)` for capacity. The old opaque integer store, `f2i`/`i2f`, pools, and address-holder fields are gone. Predicates and events are decorated methods referenced directly. Replace `@collect` with `@on_end`, an initialization process with `@on_start`, and `@function` with `@cb.function`. Functions now annotate their parameters and return type (`float`, `int`, `bool`, a model class, or `None`) and dispatch on the model's actual class, so subclasses can override them. Undecorated methods are not callable from compiled code.

## Experiments and results

```python
import cimba as cb
from cimba import inputs

model.base_stock = cb.sweep(250.0, 300.0, 350.0)
from tutorial.multi_echelon_inventory import stationary
model.demand = inputs.generated(stationary(history, mean_block=7))
model.orders.capture()

experiment = cb.Experiment(
    model, replications=100,
    window=cb.Window(warmup=30.0, duration=365.0), seed=7,
)
results = experiment.run(workers=4)
samples = results[model].service_level
print(samples.summary())
print(results[model].demand.source)
print(results[model].demand.consumed)
```

Configure parameters, sources, and captures through their objects. `cb.sweep` creates independent axes; `cb.sweeps` links axes. `Experiment` accepts run settings only. Replace `exp.trials`, `exp["name"]`, flattened component names, and result namespaces with the immutable object-indexed `Results`. Outputs have `(design points, replications)` samples. `results.failed` and `results.failure_reasons` identify failed trials; `experiment.only(trials=[i])` reruns a trial. Use `samples.summary()` and `samples.compare(a=0, b=1)` for post-run statistics. Check and fit input models externally. Replace `model.process_dag()` with `cimba.diagrams.process_graph(model)`; it renders with the same `to_mermaid()`/`to_dot()` methods and also draws spawned models and inputs. `cimba.diagrams.structure(model)` draws the object tree. Reports belong in Python after the run; `cb.log` handles compiled trial logging.

## Runtime and package changes

Model construction no longer compiles. Classes compile on first run and are reused when you change the instance graph, parameter values, or input sources. The old precompile plan, fork compiler, pickle cache, AST rewriting, private `_model` helpers, Cython/cffi entry points, and low-level experiment/thread-hook APIs were removed. `cimba.random` remains public. The native runner is a plain C library loaded through `ctypes`; model callbacks link directly to its verbs through Numba.

All scripts in [`tutorial/`](tutorial/README.md) use the current API. Start with [`tut_1_1.py`](tutorial/tut_1_1.py), then the [multi-echelon inventory example](tutorial/multi_echelon_inventory.py) for joint, time-indexed data.
