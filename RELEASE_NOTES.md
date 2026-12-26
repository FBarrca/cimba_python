# Unreleased

- **Waiting processes are no longer passed over.** A process that released a
  `Resource` unit and asked for it again at the same instant got it back before
  the processes already waiting, whatever their priority. `cb.acquire_any`,
  `Container`, `FractionalContainer`, `Store` and `PriorityStore` did the same.
  Units now go to the front of the line, as documented. Results change for
  models where a process asks for units at the instant others are waiting for
  them. Waits can be shorter for those that were passed over, and some
  models that used to get stuck now finish. Remove any `cb.hold(0.0)` added
  after a release to work around this.
- **`Process.priority_set()` no longer aborts Python** when the other process
  has just been granted a unit, or woken by a condition, and has yet to run.
- **`Container.put(0)` does nothing** instead of aborting Python.
- **Cimba 3.1.2.** The engine moves from 3.0.1 to 3.1.2. Processes waiting for
  the same process or event now wake in the order they started waiting, and a
  `get` or `put` of a container that is served in parts keeps its place in
  line. Results can change where several things happen at one instant.
- **Native ABI 12.** Rebuild source installations.

# PyCimba 0.13.0

**A model can now solve a Pyomo problem during a trial.** Write a linear or
mixed-integer problem with Pyomo and decorate the method that fills it in:

```python
class Factory(cb.Model):
    @cb.solvers.highs(problem)
    def plan(self, m):
        m.need[0] = self.demand

    @cb.process
    def run(self):
        plan = self.plan()      # fill in, solve, return the plan
        made = plan.make[0]
```

HiGHS solves the problem in native code inside each trial, without calling
Python. Results are the same for any number of workers. Combined with
`cb.Optimization` this covers cost function approximations, as in the
[wind and battery tutorial](tutorial/wind_battery.py). Read
[Solving problems during a trial](docs/concepts/solvers.rst) for what can be
converted. Install it with `pip install "pycimba[highs]"`.

- **Lists of models can be iterated.** `for drink in self.drinks` now compiles
  in model code for every list field: `list[M]`, `list[cb.Ref[M]]` and lists
  of entity references such as `list[cb.Ref[cb.Resource]]`. `enumerate()` and
  `zip()` work too. Each step gives the same item as `self.drinks[i]`, so
  calls run the override of the item's actual class.
- **`None` items can be tested.** `item is None` was always `False` in
  compiled code for an item of a `list[cb.Ref[M]]`, read by index or in a
  loop. It is now `True` for a `None` item.
- **Changed return types: every integer is a signed `int64`.** These calls
  returned `uint64` in compiled code, which Numba combines with `int64` into
  `float64`, so `min(wanted, self.stock.level())` was not an amount that
  `get()` accepts:

  - `Container.level()`
  - `Store.length()`, `PriorityStore.length()`, `PriorityStore.enqueue()` and
    `PriorityStore.position()`
  - `Resource.available()`, `Resource.capacity()` and `Resource.held()`
  - `Dataset.sample_count()`
  - `Process.timer_set()`
  - `cb.random.bernoulli()`, `binomial()`, `geometric()`,
    `negative_binomial()` and `poisson()`

  Models that convert these results with `int()` or `np.int64()` keep working,
  and the conversion is no longer needed. Check code that relied on
  unsigned arithmetic or on the mixed result being a float. A count above
  `2**63 - 1` now reads as `2**63 - 1`. `Container.get()` and `put()` still
  reject floats, including whole numbers.
- **Removed: `cimba.analysis` and the `analysis` extra**, both deprecated in
  0.12. Use `Samples.summary()` and `Samples.compare()` for statistics and
  check generated inputs externally. See the
  [migration guide](MIGRATION.md#simulation-statistics) for each replacement.
- **Native ABI 11.** Rebuild source installations.

The [tutorial](https://fbarrca.github.io/cimba_python/tutorial/) now reads as one
textbook. New chapters cover sequential decisions around a bottling plant,
planning ahead, learned values, stress tests and proving a policy.

# PyCimba 0.12.0

**PyCimba can now use fitted scikit-learn and LightGBM models as simulation
inputs.** In the [delivery example](tutorial/dispatch_forecast.py), a van
requests a travel time prediction when it leaves. If the first trip runs
late, the model uses the new departure time to predict the second trip.

## Installation and upgrades

The distribution is now `pycimba`. Keep using `import cimba as cb`.
If you're upgrading from `cimba`, uninstall it first because both
distributions install the same Python module.

```bash
python -m pip uninstall cimba   # only if the old distribution is installed
python -m pip install pycimba
```

Install `pycimba[sklearn]` for fitted models. For LightGBM estimators and
native boosters, run `python -m pip install "pycimba[sklearn]" lightgbm`.
The core package still requires only Numba and typing_extensions. PyCimba
is independent of the Cimba C library and its author, Asbjørn M. Bonvik.

## Predictions during a trial

Bind a fitted estimator or pipeline with `van.duration = cb.inputs.sklearn(fitted)`.
PyCimba converts the model once. Each worker then makes predictions in
native code using the features supplied by its own trial. PyCimba detects
classifiers and preserves available feature names and class labels.

| Result | Call inside a process | Example |
| --- | --- | --- |
| One value | `self.duration.predict(km, stops, cb.now())` | [Travel time](tutorial/dispatch_forecast.py) |
| Several values | `self.forecast.predict_into(values, *features)` | [Vector forecasts](docs/concepts/predictions.rst) |
| Class probabilities | `self.risk.predict_proba(self.probabilities, *features)` | [Late orders](tutorial/rush_orders.py) |

- Supply a row of features with a `cb.Array`. The [rolling forecast](tutorial/rolling_forecast.py)
  uses `cb.inputs.sklearn(forecaster.estimator)` to predict tomorrow's orders
  from each trial's recent demand using a random forest fitted with skforecast.
- Use `cb.Input[float]` and `cb.Array[float]` for probabilities. The compiler
  checks both for `predict_proba()`. Workers also reject integer or Boolean
  destinations when a classifier supplies probabilities through `predict_into()`.
- Set `record=True` to save each request and prediction. Replay works without
  the fitted model and checks the time, operation, features and output type.
  `results.meta.predictions.requests` counts live evaluations, including
  retries. Replays add none.

In the [delivery classifier benchmark](benchmark/README.md#forecasting-and-classification-tutorials-with-simpy),
30,000 routes with 360,000 predictions took **49.05 ms with PyCimba** and
**2.50 s with SimPy**. These are medians of three warm runs with 16 workers
on a Ryzen 7 9700X. The timings include native inference in PyCimba and
scikit-learn calls in SimPy. All simulated outcomes matched.

## Four ways to supply inputs

| Source | When to use it |
| --- | --- |
| `cb.inputs.dist` | Draw from a distribution as the trial runs. |
| `cb.inputs.trace(history)` | Replay the same observations in every replication. |
| `cb.inputs.generated(draw)` | Generate a path per replication with a function taking `(rng, n)`. |
| `cb.inputs.sklearn(fitted)` | Predict from the current state of the simulation. |

- Use `cb.IndexedInput` for values that belong to a case. Reading
  `work[case_id]` returns that case's work even when service order changes.
- Generate related series together with named columns or batch multiple
  replications. A finite time window or indexed size can supply the length.
  Prefix-stable generators can opt into extension up to `max_length`.
- Repeated runs of the same experiment can reuse the assignment of generated
  inputs to trials when the sources and seed order match. Predictions still
  run each time the model requests them.
- `Series(available_after=...)` controls when each observation becomes
  readable. Time and availability checks account for roundoff at decimal
  boundaries. Existing series allow unrestricted reads by default.
- Set `record=True` to retain generated paths. Use `record.prefix(point, replication)`
  to inspect the values through the furthest position read and
  `record.realization(point, replication)` to replay them.

## Results and reruns

- `Samples.mean()`, `std()`, `quantile()` and `summary()` summarize finite
  replications per design point. Passing any argument to `mean()` or `std()`,
  including `dtype=float`, selects NumPy's reduction rules.
- Use `compare(a=0, b=1)` for paired differences. Summaries and comparisons
  work with the core package. Install `pycimba[stats]` for Student's t intervals.
- Rerun failures with `experiment.only(trials=results.failures())` or select
  flat indices or `(point, replication)` pairs. Tables and failure reports
  keep the original coordinates. `TrialsFailed.failure` includes the first
  failed trial's seed and reason.
- Experiments launched from multiple threads take turns using the engine.
  Trials within an experiment still run in parallel. `end_trial` now stops
  the caller immediately in scheduled callbacks and lifecycle hooks.

## Breaking changes and deprecations

- **Input helpers removed.** Replace `inputs.bootstrap`, `inputs.fit`,
  `inputs.FitResult` and `inputs.fitted` with external fitting or resampling.
  Pass fitted parameters to `inputs.dist` or a sampler to `inputs.generated`.
  See the [replacement recipes](MIGRATION.md#input-helpers-removed-in-012).
- **Table column names changed.** `results.to_table()` uses full instance
  paths so two depots of the same class keep separate columns. Access via
  `results[depot].stock` is unchanged.
- **Analysis deprecated.** Move statistics to `Samples` and check generated
  inputs externally. The `cb.analysis` namespace and `analysis` extra will
  be removed in 0.13. See the [migration guide](MIGRATION.md#simulation-statistics).
- **Native ABI 10.** Rebuild source installations and regenerate earlier
  [prediction recordings](MIGRATION.md#prediction-calls-and-recordings).

# PyCimba 0.11.0

Released 2026-12-12.

This release reduces the time to the first result for large compiled
models. The 98-class fulfillment benchmark took 2.86 seconds to produce
its first result, down from 24.50 seconds in 0.10.1. Peak memory fell from
725 to 190 MiB. Both builds used Numba 0.68.1 on the same Linux x86_64
machine.

- Large models compile their methods and entry points together per class.
  Compatible inherited methods and generated callbacks can share code.
  Focused runs compile only the trees they need. The public modeling and
  experiment APIs and the native ABI version stay the same.
- The compiler now distinguishes native handles and input slots from
  ordinary models and NumPy records with similarly named fields. Code
  that tries to call an entity operation on an ordinary field fails during
  compilation.
- Experiments reuse prepared layouts, fixed settings and derived seeds.
  The first execution of a tree fixes its entity settings and capture
  requests. Create a new experiment to change them afterward.
- `input_memory` counts the distinct initial rows a chunk actually uses.
  Some sweeps now fit a smaller budget or use fewer chunks. Temporary
  generator arrays, extensions, trial blocks and results use additional
  memory. An invalid custom row shape now fails before native execution.
- Joint bootstrap columns share sampled indices. Distribution replay fills
  a whole array in one native call. Uncaptured stores skip history recording.
  Capture buffers are released even if another trial fails during retry or
  copying the result raises an exception.
- The package now requires Numba 0.68 or newer. Development builds use
  Numba 0.68.1 and llvmlite 0.50.0. Their binary wheels require macOS 12
  or newer on Apple Silicon and glibc 2.27 or newer on Linux.
- Fixed `cimba.__version__` to match the package metadata. Added
  [cold compilation, fulfillment and execution benchmarks](benchmark/README.md).

# PyCimba 0.10.1

- Adds Python 3.10 support, including model references declared with forward
  annotations. Stable-ABI wheels now start at CPython 3.10 for Linux x86_64,
  Linux aarch64, Windows AMD64, and macOS arm64.
- The queue quickstart now shows how to install the `analysis` extra before
  calling `cimba.analysis.summary`.

# PyCimba 0.10.0

Released 2026-11-25.

- SciPy and statsmodels are now optional. The core package installs only
  Numba and typing_extensions (NumPy comes with Numba), which is enough to
  build models, run experiments and use every distribution, trace and
  bootstrap source. Statistics and fitting need the `analysis` extra
  (`cimba.analysis`, `inputs.fit`,
  `inputs.fitted.sieve` and fitted sources with a `period`), and
  optimization needs the `optimize` extra (`cimba.Optimization`,
  `cimba.optimize`). The `all` extra installs everything. Without its extra, a
  feature raises `ModuleNotFoundError` naming the extra to install.
  `cb.analysis`, `cb.optimize` and `cb.Optimization` now load on first
  access, and they are no longer in `cimba.__all__`, so
  `from cimba import *` doesn't bind them.

# PyCimba 0.9.6

Released 2026-11-06.

- Structural design points (#29). `cb.sweep` now works on `cb.Ref` fields
  (`flow.target = cb.sweep(review, approve)`, for models or entities) and on
  list fields, as a sweep of lists (`hub.outgoing = cb.sweep([a], [a, b])`
  for `list[cb.Ref[Node]]`, or `pool.servers = cb.sweep([s1], [s1, s2])` for
  an owned `list[Server]`, whose options may share items). Like swept child
  models, these are structural axes: each design point runs on a tree that
  holds only its options, with the same trial seeds, so independent
  structural axes cross with each other and with parameter sweeps. A
  reference from a stable model into a swept child can be linked to it,
  `cb.sweeps([a, b], [a.entry, b.entry])`, and then follows the selected
  option. `cb.Experiment(...)` now builds and checks every design point's
  tree, so a dangling reference fails there, naming its design point,
  rather than inside `run()`.

# PyCimba 0.9.5

Released 2026-11-03.

- Spawning processes on macOS is about 2.5× faster (#28). The macOS ports
  of the engine now keep a per-thread pool of guarded coroutine stacks, as
  the Linux ports do, so a stack is protected with `mprotect` once rather
  than on every spawn and retire. A churn of short-lived processes drops from
  1.75 to 0.71 µs per spawn on Apple Silicon. Linux and Windows are
  unchanged. The engine also skips fat LTO objects when the compiler rejects
  them together with `-flto`.
- `cb.release()` of a spawned model takes constant time. It used to walk
  the list of every model spawned in the trial, so trials that release
  models long after spawning them became quadratic: 400,000 late releases
  drop from 112 s to 1.4 s. A model releasing itself from its own process
  also ends through the fast exit of a returning process, so 200,000
  self-releases with 50,000 processes alive drop from 16.6 s to 0.86 s.
  Results are unchanged.

# PyCimba 0.9.4

Released 2026-11-03.

- `cb.Ref` fields can reference entities (#26): `cb.Ref[cb.Resource]` for
  one, `list[cb.Ref[cb.Resource]]` for a list, and `| None` for an optional
  one. Every entity kind can be referenced (`Resource`, `Container`,
  `FractionalContainer`, `Store[T]`, `PriorityStore[T]`, `Condition`,
  `Dataset`). Configure them with entity objects on the host, such as
  `pool.resources = [role.res for role in roles]`. In compiled code a
  referenced entity is the entity itself: all its methods, `len()` and
  bounds-checked indexing of a list. Model code can assign an entity
  reference, and `cb.spawn` takes one for a spawned model's `Ref` field.
- Building an experiment checks every entity reference: a value that is not
  an entity of the same model tree (including one of a swept option the
  tree doesn't contain), one held by a field of another type, a `None` item
  in an entity list, or a missing required reference raises
  `ModelDefinitionError` naming the field.
- `cb.acquire_any` also takes a `list[cb.Ref[cb.Resource]]` field, such as
  `cb.acquire_any(self.pool.resources, priority=p)`, with the semantics of
  the tuple form. Its length is read at run time, so one compiled method
  serves pools of any size, with no maximum; an empty list fails the trial.
  The compile error for any other argument names both forms.
- Ending a spawned process no longer costs time proportional to the number
  of live processes (#27). The engine swept its whole event queue, which
  holds an event per live process, nine times per process, so trials with
  tens of thousands of processes alive took quadratic time: 60,000 live
  workers sharing a million holds took 12.2 s and now take 1.1 s, and a burst
  of 40,000 short-lived processes costs about 3 µs per process instead of
  hundreds. Results are unchanged. The vendored engine is not modified.
- `structure()` and `process_graph()` draw entity references: a reference
  is an edge to the model holding the entity, and `acquire_any` over a list
  draws an edge from every referenced resource.

# PyCimba 0.9.3

Released 2026-11-03.

- `enum.IntEnum` members work in compiled model code (#25). They are
  frozen at compile time like other module-level constants, compare with
  members and integers, work in `if`/`elif` chains and `match`, convert with
  `int()`, `float()` and `bool()`, index NumPy arrays and model lists, and
  pass wherever an `int` or `float` is expected. Before, `float(member)`
  and similar conversions failed to compile.
- `cb.Param`, plain fields and `cb.Output` can be typed with an `IntEnum`
  (`kind: cb.Param[NodeKind] = NodeKind.TASK`). Trial memory holds the
  member's integer value. Host assignments are checked against the enum: an
  `int` that is a valid value is stored as its member, and anything else
  raises `ModelDefinitionError` naming the field. Params can be swept over
  members. In compiled code the field reads as a member and accepts writes of
  members only. Enum outputs are collected as integer values, like
  `Output[int]`. `cb.spawn` takes members for enum fields, and decisions
  can't be assigned to enum params.
- `@cb.function` parameters and return values can be typed with an
  `IntEnum`. An enum parameter takes members of that enum only; `int` and
  `float` parameters also accept members.
- A field or function typed with a plain `enum.Enum`, and converting a plain
  `Enum` member to a number in compiled code, are errors that say to derive
  the enum from `IntEnum`. Plain members still support `==`, `!=` and
  `.value` in compiled code.
- `cb.Array[T]` fields hold a per-instance table of `int`, `float` or `bool`
  whose length is configuration, on static and spawned models (#24). Static
  models take `cb.Array(n)` (zeros) or `cb.Array([values])` as a class
  default or host assignment, and a sweep of them. `cb.spawn(Case, joins=n)`
  takes an `int` length and gives a zeroed array, or uses the class default.
  Compiled code indexes, assigns, takes `len()` of and iterates arrays. Every
  index is checked: an index out of range, or a negative spawn length, fails
  the trial with a reason naming the field. A static array lives in the trial
  block; a spawned model's array is allocated at spawn and freed on release,
  at trial end or when the trial is abandoned.
- `Ref` fields can be assigned in compiled code (#24), including a model of a
  subclass, `None` for an optional reference, and an optional value, so model
  code can build linked structures of spawned models. Before, these failed to
  compile with `Cannot cast Record(...) to uint64`. Assigning another class,
  `None` to a required reference, or a child, list or array field is a
  compile error with the file and line of the assignment. An optional
  reference passed at spawn works the same way.
- Using an optional reference that is `None` as a model, for example reading
  `self.next.value` without a `None` check, now fails the trial with
  `a None reference was used as a Node model`. Before, the error was printed
  and the method returned early while the trial went on.
- `cb.spawn` is annotated to return an instance of the class it creates.
- Spawning a model with an entity, child or list field explains that
  spawned models use `cb.Array` and `cb.Ref` fields instead.

# PyCimba 0.9.2

Released 2026-11-03.

- `Resource.acquire()` and `Resource.preempt()` take a `priority=` argument
  for the request, independent of the process priority. The request priority
  decides the queue position, which holders a `preempt` may take from, and
  the priority the granted units are held at, so later preempts rank victims
  by it. `priority_set()` no longer moves such a request or holding. The
  process priority still orders same-time events, including the wakeup that
  grants the request. The default `priority=None` behaves as before.
- The documentation now states the resource ordering rules: higher priority
  first and first come, first served among equals; no bypassing a request
  that can't be fully served; `preempt` takes only from strictly lower
  holders, lowest and most recent first, and the victim loses all its units.

- Time-varying `Resource` capacity. `set_capacity(n, mode="finish")`
  changes the capacity during a trial, from processes, functions or hooks;
  `n` may be zero, and a negative `n` fails the trial. Raising it grants
  waiting requests at once, in queue order. Lowering it with `"finish"` lets
  holders keep their units (`available()` is `0` until the units in use drop
  below `n`); with `"preempt"` it preempts holders in the `preempt` victim
  order until the units in use fit. `mode` must be a string literal and is
  checked when the model compiles. `capacity()` returns the current
  capacity. The guide on policies shows a shift-calendar process.
- `Resource.mean_capacity()` is the time-weighted capacity over the window,
  and `Resource.utilization()` is `mean_in_use() / mean_capacity()` (`nan`
  when the window offered no capacity).
- `Resource(capacity=0)` is allowed. A request larger than the current
  capacity now waits for the capacity to rise instead of aborting the engine.
- A partially served `Resource` request now keeps its place in line: each
  time it waits again for the rest, it returns to its original position, so
  a later request of equal priority is no longer served before it. Models
  whose multi-unit requests wait after taking part of their amount (such as
  the cheese tutorial) can give different results for the same seed; other
  models are unchanged. `Container` and `FractionalContainer` keep the
  engine's behaviour, now documented: a partially served `get` or `put`
  rejoins the line behind waiting calls of equal priority.
- `Resource` is now implemented in PyCimba's own native layer
  (`resource.c`) on the engine's waiting-room and holding interfaces; the
  vendored Cimba engine is unmodified. Invalid amounts (`0`, negative) and
  releasing more than is held now fail the trial with a reason.
- `cb.acquire_any((r0, r1, ...), priority=None)` takes one unit from
  whichever of several resources grants first and returns its index (or the
  negative signal that ended the wait). A free unit is taken from the first
  listed resource that has one; otherwise the request waits in every
  resource's queue at the place an `acquire` would get, competing first
  come, first served with direct acquirers, and leaves the other queues the
  moment one grants. The unit is an ordinary, preemptable holding of that
  resource. Interrupts, stops, preemption and process timers leave no
  request behind. The guide on policies shows "any of several roles".
- `Condition(observe=...)` and `condition.observe(...)` make a condition
  signal itself after every change to the observed `Resource`, `Store`,
  `PriorityStore`, `Container` or `FractionalContainer`, so predicates over
  them need no manual `signal()`. Observed entities must belong to the same
  model tree, which the experiment checks. Use `acquire_any` for "one unit
  of any of these pools" and an observing condition for any other rule.
- Constructing a model now gives it its own copies of the entities declared
  as class defaults, before `__init__` runs (previously this happened when
  the experiment was set up), so `self.clerks` in `__init__` is the
  instance's own entity.
- Native ABI version 5: the trial descriptor carries the observation table.
- **Breaking:** the host-side configuration attribute of a `Resource` is
  `initial_capacity`; `capacity` is now the model-code method. Assigning
  `resource.capacity` raises `AttributeError`.

# PyCimba 0.9.1

Released 2026-10-27.

- Python 3.11 is now supported. Requires-Python is `>=3.11`, and published
  wheels are `cp311-abi3` so one wheel per platform covers CPython 3.11 and
  later.
- `Param`, `Output`, and `Ref` use `typing_extensions.TypeAliasType` so the
  same declaration markers work on 3.11 without PEP 695 `type` aliases.

# PyCimba 0.9.0

Released 2026-10-19.

- Simulation optimization. `cb.decision(low, high, step=..., log=...)`
  marks a `Param` as searchable, and `cb.Optimization(model, minimize=...)`
  (or `maximize=`) finds good values for a per-trial objective built from
  outputs. `run()` searches with differential evolution
  (`cb.optimize.DifferentialEvolution`), evaluating each generation as one
  native batch across all cores, with common random numbers and a cache of
  simulated candidates. The best few finalists are then re-run on fresh
  seeds to choose one, and the choice is estimated on independent seeds, so
  `best.estimate` is not biased by the search.
- `Optimization.evaluate()` scores candidates on the search trials, and
  `Optimization.experiment()` replays one as an ordinary `Experiment`.
  `best.apply()` writes the chosen values into the model.
- `Samples` support NumPy arithmetic (`results[m].cost + 2 * results[m].wait`),
  so objectives can combine outputs directly.
- Experiments now reject a `Param` or field value that doesn't fit its type,
  such as `2.5` for a `Param[int]`, with `ModelDefinitionError` naming the
  field. Before, NumPy truncated it.
- Finished spawned processes return their coroutine stacks for reuse, so
  models that spawn many short-lived processes allocate far less.
- New tutorial chapter, concepts, guide and reference pages on optimization.

# PyCimba 0.8.0

Released 2026-10-15.

- **Breaking:** `cb.State` is removed. Annotate per-trial values as plain
  `T`: `on_hand: cb.State[float] = 0.0` becomes `on_hand: float = 0.0`.
  Plain annotated scalars were documented as constants but were always
  writable per-trial values; a static model must now give each one a
  value, on the class or in `__init__`.
- **Breaking:** plain fields are reported as kind `"field"` by `describe()`
  and in diagrams, and `process_graph(model, state=True)` is now
  `process_graph(model, fields=True)` (the docs directive option `:state:`
  is now `:fields:`).
- An `Output` starts each trial at its default, if it has one
  (`units: cb.Output[float] = 0.0`), so processes can count into it
  directly. Without one it starts as `nan` (`float`) or `0`, as before.
- **Breaking:** `FractionalContainer` keeps its level in fixed point, with
  `decimals` decimal places (default 6). Amounts are rounded half away from
  zero to that many places once, and every put and get after that is exact,
  so the level always equals the initial level plus everything put in minus
  everything taken out. This replaces the 0.7.6 tolerance, which let a `get`
  through with up to a billionth less than requested, and could still wait on
  drift made at a larger level: after `put(100_000_000)`, `put(0.3)` and
  `get(100_000_000)`, a `get(0.3)` waited forever.
- `FractionalContainer` takes a `capacity`: `put` fills to it and waits for
  room for the rest, as on a `Container`. The default is unlimited.
- `FractionalContainer.put()` returns the amount added, as `get()` returns
  the amount obtained.
- `FractionalContainer.round()` rounds an amount as the level rounds it, so
  model code can keep sums and ratios on the level's decimals:
  `tank.round(0.1 + 0.2) == 0.3`.
- A bad `FractionalContainer` amount fails the trial with a reason naming the
  container, such as `plant.silo: put(-1) is not a finite nonnegative amount`.
- The native ABI version is now 4.

# PyCimba 0.7.6

Released 2026-10-13.

- `FractionalContainer.get()` now tolerates floating-point rounding error:
  a `get` succeeds once the level is within `math.isclose`-style tolerance of
  the amount requested, instead of waiting for a gap that is only rounding
  drift (e.g. `put(0.3)` then two `get(0.1)` no longer blocks a third
  `get(0.1)`). A real shortfall still waits, however small.
- **Breaking:** `FractionalContainer.get()` now returns the amount actually
  obtained (a `float`), instead of `None`. This can be less than requested
  when tolerance let the call through early, or when the wait was
  interrupted. Check the return value against the amount requested if your
  model needs to detect either case.

# PyCimba 0.7.5

Released 2026-10-13.

- Add `FractionalContainer`, a level with `float` amounts. `get` takes what
  is present and waits for the rest, like `Container`; capacity is unlimited.
- **Breaking:** `Container.put()` and `get()` take `int` amounts. A `float`
  amount used to be truncated silently (`put(0.7)` added nothing) and is now a
  compile-time error.
- The native ABI version is now 3.

# PyCimba 0.7.4

Released 2026-10-03.

- Fix compilation through model references and inherited fields.
- Add distribution tags for reproducible random streams across model refactors.
- Fix signed arithmetic on model collection lengths.
- Add condition wait timeouts and a boolean result.
- Support optional inputs as empty sources.
- Allow releasing static models while retaining their state and end hooks.
- Add child attachment hooks and `cb.options()` for configuring model sweeps.

# PyCimba 0.7.3

Released 2026-09-27.

- Add `cb.is_dynamic(model)` for compiled model code. It reports whether an
  instance was spawned, remains true after release, and removes the need for
  constructor flags when a class supports both static and dynamic instances.

# PyCimba 0.7.2

Released 2026-09-27.

## Faster compilation

Each model method is compiled once. The extra Numba `@cfunc` wrapper is gone;
one small native entry module per class adapts the engine's calling
conventions to the method wrappers. Fresh-process compile time drops 22–41%
on the tutorials and about 56% on classes with many processes. Simulation
runtime is unchanged.

## Fixes

- A window with warmup 0 opens as the processes start, so samples they record
  at time 0 are kept. Positive warmups are unchanged. Samples recorded in
  `@cb.on_start` hooks are still cleared when the window opens.

# PyCimba 0.7.1

Released 2026-09-26.

The first published 0.7 release. Version 0.7 replaces the Python modeling
core; the Cimba engine is unchanged. Existing 0.6 models need migrating: see
[MIGRATION.md](MIGRATION.md).

## The 0.7 modeling core

- One `cb.Model` class for static and spawned instances, with typed `Param`,
  `State`, `Output`, `Input`, `Series`, `Ref`, child and list fields, and
  native entities (`Container`, `Store`, `PriorityStore`, `Resource`,
  `Condition`, `Dataset`).
- Processes, hooks, predicates and events are decorated methods, compiled once
  per class with Numba. Rewiring, resizing, sweeping or rebinding inputs never
  recompiles.
- Inputs are configured, not coded: `inputs.dist`, `inputs.trace`,
  `inputs.bootstrap` and `inputs.fitted` sources, each with its own random
  stream per trial, recorded provenance, and explicit exhaustion policies
  (`fail`, `wrap`, `end_trial`, `extend`).
- `cb.Experiment` with `cb.sweep`, `cb.sweeps` and `Window`, common random
  numbers by default, and `Results` read through the model objects
  themselves. `cimba.analysis` provides summaries, paired comparisons and
  input checks.

## New since the 0.7 rework

- `@cb.function`: annotated methods callable from compiled code, with dynamic
  dispatch on the model's actual class, so subclasses can override them.
  Functions can call each other, recurse, spawn models and block.
- Model sweeps: sweep a child model field over model objects
  (`store.policy = cb.sweep(OrderUpTo(), MinMax())`). Each option runs on its
  own model tree, so an unselected option's processes never run, and every
  option sees the same random numbers. `results.meta.variants` reports the
  number of trees run.
- `cb.sweep` accepts a single list.
- `cimba.diagrams`: `structure()` and `process_graph()` diagrams, rendered as
  Mermaid or Graphviz DOT.
- Rewritten documentation: a guided tutorial, concept pages, how-to guides,
  reference and an architecture section with diagrams.

## Fixes

- The `end_trial` exhaustion policy now ends the trial instead of failing it.
- `Container(initial=...)` sets the starting level.
- Processes spawned during a trial are stopped at the end of the window, and
  their pending starts are cancelled.

# PyCimba 0.6.1

Released 2026-09-06.

- Update the bundled Cimba fork to 3.0.0-RC2 while retaining Apple Silicon
  coroutine switching and recovery support.
- Fix native object initialization, termination, and cleanup after abandoned
  trials, including temporary statistics objects and spawned-process registries.
- Fix Windows recovery after a trial abandons an active coroutine.
- Add `duration=None, warmup=0.0` for finite workloads that run until the event
  queue empties. Collectors and explicit sampling still run; this opt-in mode
  has no automatic recording window. Existing timed simulation defaults remain.

# PyCimba 0.6.0

Released 2026-08-23.

Version 0.6.0 moves model authoring to class-declared callbacks and adds a
model-shaped result namespace. Existing models need a small migration before
they can run on this release.

## API changes

### Breaking: callbacks are declared on model and component classes

The instance-bound callback decorators have been removed. The old form:

```python
model = Clinic()

@model.process
def arrivals(env: Clinic):
    ...

@model.collect
def collect_stats(env: Clinic):
    ...
```

must become class-body declarations using the exported `cimba.sim` markers:

```python
class Clinic(sim.Model):
    @sim.process
    def arrivals(self: "Clinic"):
        ...

    @sim.collect
    def collect_stats(self: "Clinic"):
        ...

model = Clinic()
```

The same migration applies to `@model.predicate` and `@model.event`, which
become `@sim.predicate` and `@sim.event`. Use `field="..."` when a callback
is bound to a differently named `sim.Processes`, `sim.Predicate`, or
`sim.Event` field. `@sim.function` can now also declare read-only helpers on a
model; component callbacks use the same shared declaration rules.

Callback bodies should use `self` for the root trial view. It is the
trial-local environment, not the Python model instance. Component methods also
use `self` for their component view.

### Structured experiment results

Retained outputs, captured datasets, and captured histories are now available
through `exp.results`, following the model's component tree:

```python
exp.run()
queue_means = exp.results.counters.mean_queue_length
wait_samples = exp.results.station.waits
queue_history = exp.results.station.queue
```

Output arrays preserve the existing trial and collection axes. Dataset and
history leaves have the same tuple-of-arrays shapes as `datasets()` and
`histories()`. `ExperimentResults` is exported from `cimba.sim`; parameterized
models can use `Model[YourResultsProtocol]` for static completion of the result
tree. The string-key API (`exp["..."]`) and the explicit dataset/history
accessors remain available for low-level, dynamic, and compatibility use.

### Component and callback behavior

Model and component declarations now share callback discovery, inheritance,
validation, and compilation semantics. Components can own `@sim.predicate` and
`@sim.event` callbacks, nested components retain their object paths in
structured results, and component `sim.Processes` fields are bound explicitly
with `@sim.process(field="...")` when the callback name differs from the
field name.
