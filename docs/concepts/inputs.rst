Inputs and sources
==================

**Choose how the process reads a value, then choose where it comes from.**
For example, a store orders an item at time zero. The process draws one
lead time and waits for the delivery.

.. code-block:: python

   import cimba as cb

   class Store(cb.Model):
       lead_time: cb.Input[float] = cb.inputs.dist.gamma(shape=2.0, scale=1.5)
       received_at: cb.Output[float]

       @cb.process
       def order(self):
           cb.hold(self.lead_time.next())
           self.received_at = cb.now()

   store = Store()
   results = cb.Experiment(store, replications=10, seed=7).run()
   print(results[store].received_at.mean())

Why inputs are separate
-----------------------

The **input** is the field ``lead_time``. Its **source** is a gamma
distribution. You can change the source between runs. The process still
calls ``next()`` and PyCimba reuses the compiled class.

For example, ``store.lead_time = cb.inputs.trace([2.4, 3.1, 1.8])`` replays
recorded lead times in order. Each replication starts at the first
value. Since this store orders just once, every delivery takes 2.4 time
units. To draw a random entry for each replication, see
`Binding a source`_.

Choosing a source
-----------------

Distributions, traces and generated paths work with all three
field types. For a prediction during the trial, use ``cb.Input[T]`` and
pass the features when you call the model.

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - What you want to do
     - Source to bind
   * - Draw from a distribution
     - ``cb.inputs.dist.exponential(mean=2)``
   * - Replay observations in order
     - ``cb.inputs.trace(gaps)``
   * - Generate paths before a trial
     - ``cb.inputs.generated(provider, length=100)``
   * - Predict with scikit-learn or LightGBM
     - ``cb.inputs.sklearn(fitted)``

A trace starts at the same first observation in every replication.
For a fresh demand path per replication, supply an ordinary function.

.. code-block:: python

   history = [14, 11, 12, 9, 15, 20, 17]

   def demand(rng, n):
       return rng.choice(history, size=n)

   class Shop(cb.Model):
       demand: cb.Series[float] = cb.Series(step=1)

   shop = Shop()
   shop.demand = cb.inputs.generated(demand)

PyCimba passes a seeded NumPy generator and the number of values to produce.
A finite series window or an indexed field's size supplies that number.
For a sequence or an unbounded series, pass ``length=``. Use only the
supplied RNG and keep the data fixed for deterministic replay. Policies
share the same path under common seeding. See :doc:`../guides/input_models`
for external resampling recipes.

When the prediction depends on the policy's actions, pass the relevant
state to ``predict``. For example, ``duration.predict(distance, stops, cb.now())`` uses the time
the van actually leaves. :doc:`predictions` explains how these requests
work, and :doc:`../tutorial/dispatch_forecast` shows one.

A source's ``describe()`` supplies provenance. PyCimba copies recorded data and
fingerprints it with SHA-256. For an external generator, include identifying
information such as the forecast origin or model version in ``metadata``.
The generator remains your object. Keep its state fixed during the study.
For a rolling forecast, each trial can store past observations on the
model and pass them to the fitted estimator as in :doc:`../tutorial/rolling_forecast`.
Pass the stored values as a ``cb.Array`` to send a row of lags in order.

The full catalogue, with every parameter, is in
:doc:`../reference/inputs`.

Declaring inputs
----------------

Choose the field by what identifies a value.

.. list-table::
   :header-rows: 1
   :widths: 28 29 43

   * - Value depends on
     - Field
     - Read in a process
   * - Order of draws
     - ``cb.Input[T]``
     - ``lead_time.next()`` or ``lead_time.fill(array)``
   * - Time
     - ``cb.Series[T]``
     - ``demand.now()`` or ``demand.at(t)``
   * - Case ID
     - ``cb.IndexedInput[T]``
     - ``work[case_id]``

``T`` is the type of one value, either ``float``, ``int`` or ``bool``.

A sequence advances on each ``next()``. Calling ``lead_time.fill(array)``
draws ``len(array)`` successive values. Use ``remaining()`` to check how
many draws a finite sequence has left. It returns ``-1`` for a distribution
or a prediction input.

For a prediction, use ``cb.Input[T]`` and pass current features in one request. Choose the
method by the result you need.

* ``duration.predict(*features)`` returns one value.
* ``forecast.predict_into(array, *features)`` writes one vector to a
  ``cb.Array``, for example seven days of demand.
* ``risk.predict_proba(array, *features)`` writes one probability per class.
  Use ``cb.Input[float]`` and ``cb.Array[float]``.

See :doc:`predictions` for feature order, array sizes and replay.

Time and case lookups
~~~~~~~~~~~~~~~~~~~~~

For time and case lookups, declare the time step or number of cases
on the model and assign the source on the instance.

.. code-block:: python

   class Orders(cb.Model):
       demand: cb.Series[float] = cb.Series(step=1.0)
       work: cb.IndexedInput[float] = cb.IndexedInput(size=100)

   orders = Orders()
   orders.demand = cb.inputs.trace([24, 21, 28])
   orders.work = cb.inputs.dist.gamma(shape=2.0, scale=1.5)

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

Binding a source
----------------

Use the class default for a typical run. Assign a source on the instance
to override it, or use a sweep to compare several sources.

.. code-block:: python

   observed_lead_times = [2.4, 3.1, 1.8, 2.9]

   def lead_time(rng, n):
       return rng.choice(observed_lead_times, size=n)

   resampled = cb.inputs.generated(lead_time, length=1)

   # Use the observations for this store.
   store.lead_time = resampled

   # Or compare the two sources, one design point each.
   store.lead_time = cb.sweep(cb.inputs.dist.gamma(shape=2.0, scale=1.5), resampled)
   results = cb.Experiment(store, replications=10, seed=7).run()
   print(results[store].received_at.mean())

Distribution parameters can also be swept:
``cb.inputs.dist.exponential(mean=cb.sweep(1.0, 1.5, 2.0))``, or derived from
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

Bind related fields to members of one
``cb.inputs.generated(provider, columns=("north", "south"))`` group.
Each path is drawn jointly. A tag selects a stream, while the generator
controls the dependence between columns.

With ``cb.inputs.sklearn`` use a deterministic predictor.
To add uncertainty, draw
a residual from a separate input. If a change of policy reorders jobs,
use an ``IndexedInput`` for variation that needs to stay with each job.

.. note::

   Renaming or moving an untagged input changes its random stream. Use a
   stable tag, such as ``cb.inputs.dist.normal(sd=2, tag="vendor:7:lateness")``,
   to preserve draws across refactors. Use distinct tags for independent
   streams; matching tags and distribution parameters reproduce the same
   draws for a given trial seed.

Model-internal randomness that isn't a real-world input, such as routing coin
flips, can use :mod:`cimba.random` instead. It draws from the trial's
default stream.

When a finite source runs out
-----------------------------

Traces and generated paths have finite lengths. What
happens when model code asks for more is set per source with
``on_exhausted``:

.. list-table::
   :header-rows: 1
   :widths: 16 22 62

   * - Policy
     - Default for
     - Behavior
   * - ``"fail"``
     - ``cb.inputs.trace``, ``cb.inputs.generated``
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
     - (opt in)
     - Transparently regenerate a longer row and rerun the trial (below).
       Only for prefix-stable sources.

A ``Series`` bound to a normal ``"fail"`` trace that is too short for the
window is rejected at experiment construction. A replayed realization can be
shorter because the original run might have read only some positions.

Transparent extension
~~~~~~~~~~~~~~~~~~~~~

A generator is **prefix-stable** when drawing a longer row from the same
random stream preserves every value in the shorter row. For extension, explicitly request both
``prefix_stable=True`` and ``on_exhausted="extend"``.

1. For a finite ``Series`` the default initial length covers the window
   including warm-up and cool-down. For ``IndexedInput`` it is the declared
   size. For an unbounded series or a sequence, pass ``length`` to
   ``cb.inputs.generated``.
2. A read past the end stops the trial. PyCimba identifies the exact binding,
   even when the read occurred through a spawned copy.
3. PyCimba grows the row to twice its length or the required position,
   whichever is larger, capped by ``max_length``. It checks the entire old
   prefix and retries the affected trial with the original seed.
4. Requests over the limit fail with the input name and requested length.
   By default the ceiling is the larger of the initial length and
   ``cb.inputs.DEFAULT_MAX_LENGTH`` (1,048,576 positions per column).

``results[model].x.extended`` counts extensions per trial.
``results.meta.extensions`` gives the total. See :doc:`../guides/custom_sources`
for a test of prefix stability.

Where rows are generated
------------------------

Distribution sources draw inside the trial, in C, one value per ``next()``.
Python prepares generated rows on the host. Trials can share a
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
A prediction input uses the same fitted model in every copy. The owner's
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
   draws = record.prefix(0, 3)  # read-only raw values
   store.lead_time = record.realization(0, 3)
   replay = cb.Experiment(store, seed=99).run()
   assert replay[store].received_at[0, 0] == results[store].received_at[0, 3]

For a series or indexed field, reads of 5, 0, 5 give ``consumed == 6``.
The prefix includes positions 0 through 5 in order, even when the trial
skipped positions 1 through 4. A wrapping source repeats its values as
needed. ``rows(p, r)`` keeps the older behavior of returning a trace's
entire reference array. Use ``prefix`` for consistent behavior across sources.

Generated inputs normally replay from the same seed, stream and generation
length. ``cb.inputs.generated(..., record=True)`` retains the actual rows in
the results. A ``realization`` freezes just the prefix as a reusable trace.
It fails on a new position beyond that prefix. To reproduce a whole trial,
preserve the rest of the configuration and the original seed as well.

With ``record=True`` on ``cb.inputs.sklearn``, ``record.requests(p, r)``
shows the features and values of each prediction. ``prefix`` flattens
the returned values. A ``realization`` replays them without the fitted model,
after checking that the trial makes the same requests at the same
simulation times. Without recording, the
counts and source descriptions remain available but a seed alone can't
reconstruct the features.

:doc:`../guides/input_models` shows how to select, check and compare sources.
