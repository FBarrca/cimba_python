Inputs and sources
==================

This page covers the idea that sets PyCimba apart:

   **A model declares what variability it consumes. Where the values come
   from is configuration.**

The same compiled model can draw service times from a gamma distribution
today, replay last year's log tomorrow, and run on a thousand bootstrap
resamples of that log next week. Its code doesn't change, and neither do the
other inputs' values.

Why inputs are separate
-----------------------

In most simulation libraries, randomness is written into the model:
``service = rng.gamma(2.0, 0.5)``. That's fine until you want to use data.
Replaying a log or resampling it then means rewriting every place the
distribution was drawn, adding cursors and array bounds, and worrying about
running out. It also ties every random draw to one shared stream, so drawing
one extra number anywhere shifts every value after it. Comparisons between
scenarios get noisier.

PyCimba splits the concern in two:

.. list-table::
   :widths: 25 75

   * - **Input** (in the model)
     - *What* is consumed: "a sequence of inter-arrival times", "daily demand
       for this store" or "work for this case". Read the next value,
       look up a time bucket or use a case index.
   * - **Source** (in the configuration)
     - *How* values are produced: a distribution, a recording, a resample or
       an externally generated scenario. Assigned to the input on the model
       object, or swept.

Declaring inputs
----------------

.. code-block:: python

   class Store(cb.Model):
       # A sequence: each call to next() consumes one value.
       lead_time: cb.Input[float] = inputs.dist.gamma(shape=2.0, scale=1.5)

       # A time series: one value per bucket of `step` time units.
       demand: cb.Series[float] = cb.Series(step=1.0, origin=0.0)

       # Work belongs to each order, even when policies reorder the queue.
       work: cb.IndexedInput[float] = cb.IndexedInput(size=100)

       # Integer and boolean inputs are converted when read.
       batch: cb.Input[int] = inputs.dist.poisson(mean=3)
       open_today: cb.Series[bool] = cb.Series(step=1.0)

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Kind
     - Read in model code
     - Semantics
   * - ``Input[T]``
     - ``x.next()``
     - Returns the next value of the sequence and advances the cursor.
   * -
     - ``x.predict(*features)``
     - Requests a prediction based on current model state.
   * -
     - ``x.predict_proba(array, *features)``
     - Writes one probability per class from ``Input[float]`` into ``Array[float]``.
   * -
     - ``x.fill(array, *features)``
     - Fills a ``cb.Array`` with one prediction vector or successive
       sequence values when called without features.
   * -
     - ``x.remaining()``
     - Values left in a finite source, or ``-1`` for a distribution
       or an ONNX input.
   * - ``Series[T]``
     - ``x.now()``
     - The value of the bucket containing ``cb.now()``.
   * -
     - ``x.at(t)``
     - The value of the bucket containing time ``t``.
   * - ``IndexedInput[T]``
     - ``x[case_id]``
     - The value for that case, with ``0 <= case_id < size``.

A ``Series`` maps time to a **bucket**, ``floor((t - origin) / step)``, and
bucket *k* is the *k*-th value of the source. Reading the same bucket twice
returns the same value. Skipping buckets doesn't shift later ones. A
distribution-fed series draws buckets in order and remembers them, so
``at()`` can look back at any earlier bucket. Reading before ``origin`` is an
error.

For a timetable, reading next week's departures today makes sense.
For orders received over the course of a day, specify when they
become known. With ``cb.Series(step=1, available_after=0.5)``, bucket 0
is readable from time 0.5 and bucket 1 from time 1.5. An early read
fails the trial. Omitting ``available_after`` leaves the whole series
accessible.

With decimal steps, ``0.3`` and ``0.1 + 0.2`` reach the same boundary.
For example, ``cb.Series(step=0.1, available_after=0.1)`` makes bucket 2
readable at time ``0.3``. At ``0.29999`` a read of ``at(0.2)`` still fails.

The default after ``=`` is optional for ``Input`` (a class default source)
and required for ``Series`` (its ``step``/``origin``). A ``Series`` declared
with ``cb.Series(step=...)`` still needs a source bound before running.

Use ``IndexedInput`` when a value belongs to a case. Suppose a FIFO policy
handles cases 0, 1, 2 and a priority policy handles them in reverse order.
With ``work.next()`` the first job gets the first draw under both policies.
With ``work[case_id]`` case 0 gets the first draw under both policies.
Repeated reads return the same value. Native distributions draw and cache
positions in order up to the highest requested index. Map external IDs to
dense integers in Python and bind a source on the instance. Negative
indices, indices at or above ``size`` and slicing are unsupported.

Declare ``values: cb.Input[float] | None`` to allow an unbound input.
It behaves as an empty source: ``remaining()`` is zero and ``next()`` fails
the trial. Bind a source to consume values normally, or include ``None``
in a source sweep.

Choosing a source
-----------------

.. list-table::
   :header-rows: 1
   :widths: 18 32 26 24

   * - Kind
     - Constructed with
     - Values produced
     - Finite?
   * - distribution
     - ``inputs.dist.exponential(mean=2)`` … (27 distributions)
     - inside the trial, on the input's own stream
     - never
   * - trace
     - ``inputs.trace(array, on_exhausted=...)``
     - the recorded array, replayed as-is
     - yes
   * - resample
     - ``inputs.bootstrap.iid / stationary / joint``
     - rows generated on the host per replication
     - extended up to the configured limit
   * - external scenario
     - ``inputs.generated(generator)``
     - one or several related series, optionally in batches
     - fixed by default, optionally extendable
   * - fitted model
     - ``inputs.sklearn(fitted)`` or ``inputs.onnx(graph)``
     - a prediction in the native worker
     - on demand

When customer orders are independent of the policy, draw a path with
``generated`` and reuse it across policies. When the prediction depends
on the policy's actions, pass the relevant state to ``predict``. For
example, ``duration.predict(distance, stops, cb.now())`` uses the time
the van actually leaves. :doc:`predictions` explains how these requests
work, and :doc:`../tutorial/dispatch_forecast` shows one.

A source's ``describe()`` supplies provenance. PyCimba copies recorded data and
fingerprints it with SHA-256. For an external generator, include identifying
information such as the forecast origin or model version in ``metadata``.
The generator remains your object. Keep its state fixed during the study.
For a rolling forecast, each trial can store past observations on the
model and pass them to an ONNX input as in :doc:`../tutorial/rolling_forecast`.
Pass the stored values as a ``cb.Array`` to send a row of lags in order.

The full catalogue, with every parameter, is in
:doc:`../reference/inputs`.

Binding a source
----------------

A source reaches an input in one of three ways, most specific first:

.. code-block:: python

   store = Store()

   # 1. assign on the instance (in __init__ or later)
   store.lead_time = inputs.bootstrap.iid(observed_lead_times)

   # 2. sweep several sources: one design point each
   store.lead_time = cb.sweep(inputs.dist.gamma(shape=2.0, scale=1.5),
                              inputs.bootstrap.iid(observed_lead_times))

   # 3. otherwise the class default applies

Distribution parameters can also be swept:
``inputs.dist.exponential(mean=cb.sweep(1.0, 1.5, 2.0))``, or derived from
another sweep with ``axis.map(f)``.

Binding never touches compiled code. A class compiled once serves every
source you bind to it.

Random streams and common random numbers
----------------------------------------

Each input owns an **independent random stream** in each trial. It is derived
from the replication's seed and the input's identity: its canonical path
(``network.facilities[2].demand``) or an explicit source ``tag``. This
has two important consequences:

* **Inputs don't disturb each other.** If one process draws twice as many
  service times, the arrival times don't change. You can add, remove or
  reorder consumption in one part of the model without reshuffling the rest.
* **Design points stay synchronized.** Under the default *common* seeding,
  replication *r* has the same seed at every design point. So an input's
  values in replication *r* are the same across design points (as long as its
  source is the same). Comparisons between points are then *paired*, and
  much sharper. See :doc:`experiments`.

Joint members share a tag, so the members of
``inputs.bootstrap.joint(panel, ...)`` draw the same blocks of rows.
For external models bind related fields to members of one
``inputs.generated(provider, columns=("north", "south"))`` group.
Each path is drawn jointly. A tag selects a stream, while the generator
controls the dependence between columns.

With ``inputs.sklearn`` or ``inputs.onnx`` use a deterministic predictor.
To add uncertainty, draw
a residual from a separate input. If a change of policy reorders jobs,
use an ``IndexedInput`` for variation that needs to stay with each job.

.. note::

   Renaming or moving an untagged input changes its random stream. Use a
   stable tag, such as ``inputs.dist.normal(sd=2, tag="vendor:7:lateness")``,
   to preserve draws across refactors. Use distinct tags for independent
   streams; matching tags and distribution parameters reproduce the same
   draws for a given trial seed.

Model-internal randomness that isn't a real-world input, such as routing coin
flips, can use :mod:`cimba.random` instead. It draws from the trial's
default stream.

When a finite source runs out
-----------------------------

A trace has a fixed length; a resample is generated at some length. What
happens when model code asks for more is set per source with
``on_exhausted``:

.. list-table::
   :header-rows: 1
   :widths: 16 22 62

   * - Policy
     - Default for
     - Behavior
   * - ``"fail"``
     - ``inputs.trace``, ``inputs.generated``
     - The trial is abandoned and recorded as failed, with a reason such as
       ``"shop.gaps exhausted after 1000 values"``. Other trials continue.
   * - ``"wrap"``
     - (opt in)
     - Start again from the first value.
   * - ``"end_trial"``
     - (opt in)
     - End the trial when the input runs out, exactly like ``cb.end_trial()``:
       the event loop stops, ``on_end`` hooks run and the trial succeeds.
       ``consumed`` tells you how far it got.
   * - ``"extend"``
     - empirical bootstraps
     - Transparently regenerate a longer row and rerun the trial (below).
       Only for prefix-stable sources.

A ``Series`` bound to a normal ``"fail"`` trace that is too short for the
window is rejected at experiment construction. A replayed realization can be
shorter because the original run might have read only some positions.

Transparent extension
~~~~~~~~~~~~~~~~~~~~~

A generator is **prefix-stable** when drawing a longer row from the same
random stream preserves every value in the shorter row. Empirical bootstraps
have this property. External generators must explicitly request both
``prefix_stable=True`` and ``on_exhausted="extend"``.

1. For a finite ``Series`` the default initial length covers the window
   including warm-up and cool-down. For ``IndexedInput`` it is the declared
   size. For an unbounded series or a sequence, pass ``length`` to
   ``inputs.generated``. Built-in bootstraps start those at 1,024 values.
2. A read past the end stops the trial. PyCimba identifies the exact binding,
   even when the read occurred through a spawned copy.
3. PyCimba grows the row to twice its length or the required position,
   whichever is larger, capped by ``max_length``. It checks the entire old
   prefix and retries the affected trial with the original seed.
4. Requests over the limit fail with the input name and requested length.
   By default the ceiling is the larger of the initial length and
   ``inputs.DEFAULT_MAX_LENGTH`` (1,048,576 positions per column).

``results[model].x.extended`` counts extensions per trial.
``results.meta.extensions`` gives the total. See :doc:`../guides/custom_sources`
for a test of prefix stability.

Where rows are generated
------------------------

Distribution sources draw inside the trial, in C, one value per ``next()``.
Resampled and externally generated rows are generated on the host. Trials can share a
read-only row when the source object, stream, seed and requested length
match. Common seeding often needs only one row per replication for a given
input. Independent seeding usually needs a separate row per trial. If the
initial rows exceed ``input_memory`` (default 1 GiB), the experiment splits
replications into chunks. The simulation values stay identical.

Spawned models and inputs
-------------------------

A dynamic model with an input field is spawned with an existing input of the
spawner: ``cb.spawn(Order, lead_time=self.lead_time)``. The new model gets its
own cursor and applies its declared time step, origin or index bound.
A distribution gets a separate stream derived from the trial
seed and spawn order. A row source replays the same row from the start.
An ONNX input uses the same graph in every copy. The owner's
record includes predictions by spawned copies, identified by ``spawn``.
For shared job identity, pass a ``cb.Ref`` to the owner and read the owner's
``work[case_id]``. The owner's record then reflects the reads.

After the run: provenance, consumption, replay
----------------------------------------------

Every bound field on a static model has an
:class:`cimba.results.InputRecord` in the results.

.. code-block:: python

   record = results[store].lead_time
   record.source             # provenance per design point
   record.consumed           # prefix length per trial
   record.extended           # extensions per trial
   a = record.prefix(0, 3)   # read-only raw values
   store.lead_time = record.realization(0, 3)
   replay = cb.Experiment(store, seed=99).run()

For a series or indexed field, reads of 5, 0, 5 give ``consumed == 6``.
The prefix includes positions 0 through 5 in order, even when the trial
skipped positions 1 through 4. A wrapping source repeats its values as
needed. ``rows(p, r)`` keeps the older behavior of returning a trace's
entire reference array. Use ``prefix`` for consistent behavior across sources.

Generated inputs normally replay from the same seed, stream and generation
length. ``inputs.generated(..., record=True)`` retains the actual rows in
the results. A ``realization`` freezes just the prefix as a reusable trace.
It fails on a new position beyond that prefix. To reproduce a whole trial,
preserve the rest of the configuration and the original seed as well.

With ``record=True`` on ``inputs.sklearn`` or ``inputs.onnx``, ``record.requests(p, r)``
shows the features and values of each prediction. ``prefix`` flattens
the returned values. A ``realization`` replays them without the graph,
after checking that the trial makes the same requests at the same
simulation times. Without recording, the
counts and source descriptions remain available but a seed alone can't
reconstruct the features.

:doc:`../guides/input_models` shows how to select, check and compare sources.
