Inputs and sources
==================

An **input** is a field your process reads. A **source** supplies its values.
For example, a van needs the duration of each trip. You can draw a duration,
replay a trip log, generate a day of trips, or predict the duration when the
van leaves.

.. _why-inputs-are-separate:

Choosing a source
-----------------

.. list-table::
   :header-rows: 1
   :widths: 38 62
   :class: input-choices input-names

   * - Source
     - Use it when
   * - :ref:`cb.inputs.dist <input-dist>`
     - You want to draw from a known distribution.
   * - :ref:`cb.inputs.trace <input-trace>`
     - Each replication should replay the same observations.
   * - :ref:`cb.inputs.generated <input-generated>`
     - You want a new path per replication, prepared in Python.
   * - :ref:`cb.inputs.sklearn <input-sklearn>`
     - A fitted model needs the current state of the trial.

The first three sources work with sequences, time series and case IDs.
You can swap them without changing the process. A prediction uses
``cb.Input`` and a call that supplies the current features.
See `Declaring inputs`_ for the field types or the
:doc:`source reference <../reference/inputs>` for all options.

.. _input-dist:

Draw from a distribution with ``dist``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A van makes two trips in succession. How many minutes pass before it gets
back? Start with a gamma distribution with a mean of 15 minutes per trip
(``shape × scale``). Run the first three examples in order with the core
PyCimba installation.

.. code-block:: python

   import cimba as cb


   class Van(cb.Model):
       duration: cb.Input[float]
       finish: cb.Output[float]

       @cb.process
       def deliver(self):
           for trip in range(2):
               cb.hold(self.duration.next())
           self.finish = cb.now()


   van = Van()
   van.duration = cb.inputs.dist.gamma(shape=5, scale=3)
   draws = cb.Experiment(van, replications=4, seed=1).run()[van]
   print(draws.finish[0])

Each ``next()`` draws one value during the trial. The distribution never
runs out. ``finish[0]`` holds the four finish times at the first design
point. See the :ref:`distribution catalogue <input-distributions>` for
other families and their parameters.

.. _input-trace:

Replay fixed values with ``trace``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Suppose yesterday's trips took 12 and 18 minutes. Give
:ref:`the van <input-dist>` those two observations. Every replication
starts at the first value, so each van finishes at minute 30.

.. code-block:: python

   minutes = [12, 18]
   van.duration = cb.inputs.trace(minutes)
   fixed = cb.Experiment(van, replications=4, seed=1).run()[van]
   print(fixed.finish[0])  # [30. 30. 30. 30.]

A trace also works for a fixed schedule or a forecast shared by all
replications. A third draw would fail the trial by default.
See :doc:`../guides/recorded_data` for other ways to handle the end of a log.

.. _input-generated:

Prepare a path with ``generated``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To explore different days, sample :ref:`the two trip times <input-trace>` with
replacement. The van can now finish at minute 24, 30 or 36. Its process
still calls ``self.duration.next()`` twice.

.. code-block:: python

   def trips(rng, n):
       return rng.choice(minutes, size=n)


   van.duration = cb.inputs.generated(trips, length=2)
   sampled = cb.Experiment(van, replications=4, seed=1).run()[van]
   print(sampled.finish[0])
   print(sampled.duration.prefix(0, 0))  # Both trips in the first replication

Pass the function itself. PyCimba supplies a seeded NumPy random generator
and the number of values to return. Your function runs in Python before
the trial. Use ``rng`` for all random draws and keep the data fixed so
PyCimba can reproduce the path.

* For a sequence, pass ``length=``. Here each replication needs two trips.
* For a ``Series`` with a finite window or an ``IndexedInput`` with a known
  size, PyCimba can infer the length. An unbounded series needs ``length=``.
* For related values such as trip duration and fuel use, generate both
  columns together. See :ref:`related columns and batches <generated-columns>`.

.. _input-sklearn:

Predict at departure with ``sklearn``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now assume traffic builds up during the day. The second departure time
depends on how long the first trip took. Call ``predict(cb.now())`` at
each departure so the fitted model gets the time reached in that trial.

Install ``pycimba[sklearn]`` to run this example on its own.
The training rows pair departure minutes 0, 12 and 24 with trip durations
of 12, 18 and 24 minutes.

.. code-block:: python

   import cimba as cb
   from sklearn.linear_model import LinearRegression


   class TimedVan(cb.Model):
       duration: cb.Input[float]
       finish: cb.Output[float]

       @cb.process
       def deliver(self):
           for trip in range(2):
               cb.hold(self.duration.predict(cb.now()))
           self.finish = cb.now()


   fitted = LinearRegression().fit([[0], [12], [24]], [12, 18, 24])
   timed = TimedVan()
   timed.duration = cb.inputs.sklearn(fitted, record=True)
   out = cb.Experiment(timed).run()[timed]

   for request in out.duration.requests(0, 0):
       print(request.time, request.values[0])
   print(out.finish[0, 0])

.. code-block:: text

   0.0 12.0
   12.0 18.0
   30.0

The first trip takes 12 minutes. That sets the next departure at minute
12, when the model predicts 18 minutes. If a policy delays departure, the
prediction uses the new time.

Use the same ``cb.inputs.sklearn(fitted)`` call for scikit-learn and
LightGBM, including pipelines and native LightGBM boosters. Install
``lightgbm`` separately for those models.

* ``predict(*features)`` returns one value.
* ``predict_into(array, *features)`` writes the targets of one prediction.
* ``predict_proba(array, *features)`` writes one probability per class.
  Use ``cb.Input[float]`` and ``cb.Array[float]``.

Pass features in training order. See :doc:`predictions` for array sizes,
preprocessing, precision and classification examples.

.. _input-fields:

Declaring inputs
----------------

The **source** determines the values. The **field** determines which
value a process gets. Choose the field by what identifies an observation.
``T`` is ``float``, ``int`` or ``bool``.

.. list-table::
   :header-rows: 1
   :widths: 41 59
   :class: input-choices

   * - Field
     - How a process selects a value
   * - ``cb.Input[T]``
     - By draw order with ``x.next()`` or ``x.fill(array)``
   * - ``cb.Series[T]``
     - By time with ``x.now()`` or ``x.at(t)``
   * - ``cb.IndexedInput[T]``
     - By case ID with ``x[case_id]``
   * - ``cb.Input[T]``
     - By current features with ``x.predict(t)``

``fill(array)`` takes ``len(array)`` successive draws.
``predict_into(array, *features)`` fills the array from one feature row.
``remaining()`` counts unused sequence values and returns ``-1`` for a
distribution or predictor. An unbound ``cb.Input[float] | None`` has zero
values left and a draw fails the trial.

Time and case lookups
~~~~~~~~~~~~~~~~~~~~~

A **series** keeps a value with a time interval. An **indexed input**
keeps it with a case even if a policy changes the service order. Declare
the step or size on the class and bind the sources on the instance.

.. code-block:: python

   class Orders(cb.Model):
       demand: cb.Series[float] = cb.Series(step=1)
       work: cb.IndexedInput[float] = cb.IndexedInput(size=3)
       day_one: cb.Output[float]
       first_job: cb.Output[float]

       @cb.on_start
       def inspect(self):
           self.day_one = self.demand.at(1.5)
           self.first_job = self.work[2]


   orders = Orders()
   orders.demand = cb.inputs.trace([24, 21, 28])
   orders.work = cb.inputs.trace([5, 2, 8])
   values = cb.Experiment(orders).run()[orders]
   print(values.day_one[0, 0], values.first_job[0, 0])  # 21.0 8.0

* In a process, ``self.demand.at(1.5)`` reads 21. The bucket index is
  ``floor((t - origin) / step)``. A read before ``origin`` fails.
* ``self.work[2]`` reads 8 even if case 2 runs first. Map external IDs to
  integers from 0 through ``size - 1``. Negative indices and slicing are
  unsupported.

Repeated reads of the same bucket or case return the same value.
Distribution sources draw and cache positions up to the highest one read.

By default, the whole series is accessible, which suits a timetable.
For observations released at midday, declare
``cb.Series(step=1, available_after=0.5)``. Day 0 becomes readable at time
0.5 and day 1 at 1.5. An early read fails the trial. PyCimba allows for
clock roundoff, so with ``step=0.1`` and ``available_after=0.1`` the value at
0.2 is available at 0.3. See :class:`cimba.Series` for the timing rules.

Binding a source
----------------

A source on the class supplies a default. Assign a source on the instance
to override it. To compare sources, bind a sweep. Using ``Van``, ``minutes``
and ``trips`` from the first three examples, this runs four replications
at each of three design points with one compiled class.

.. code-block:: python

   van.duration = cb.sweep(
       cb.inputs.dist.gamma(shape=5, scale=3),
       cb.inputs.trace(minutes),
       cb.inputs.generated(trips, length=2),
   )
   comparison = cb.Experiment(van, replications=4, seed=1).run()[van]
   for point, source in enumerate(comparison.duration.source):
       print(source["method"], comparison.finish[point].round(1))

.. code-block:: text

   dist.gamma [42.4 27.3 19.1 33.1]
   trace [30. 30. 30. 30.]
   generated [36. 24. 24. 30.]

You can also sweep a distribution parameter. Set ``means = cb.sweep(1.0, 1.5)``
and pass ``mean=means`` to ``cb.inputs.dist.exponential``, or derive it from
another sweep with ``axis.map(f)``.

.. _after-the-run-provenance-consumption-replay:

Inspect and replay a trial
--------------------------

The third point uses generated trips. Inspect the first replication,
then give a fresh van exactly those trips.

.. code-block:: python

   record = comparison.duration
   print(record.source[2]["method"])  # generated
   print(record.consumed[2, 0])       # 2
   print(record.prefix(2, 0))         # [18. 18.]

   rerun = Van()
   rerun.duration = record.realization(2, 0)
   replay = cb.Experiment(rerun, seed=99).run()[rerun]
   assert replay.finish[0, 0] == comparison.finish[2, 0]

Each :class:`cimba.results.InputRecord` describes its source per design
point. ``prefix(point, replication)`` returns the raw values through the
furthest position read. Reading cases 5, 0, 5 consumes a prefix of six.
A wrap repeats values as needed. For a trace, ``rows()`` returns the full
reference array, even if the trial used only part of it.

* For ``dist``, PyCimba reconstructs draws from the trial seed and stream.
* For ``trace``, PyCimba keeps a copy of the input data.
* For ``generated``, PyCimba normally calls the generator again with the
  original seed, stream and length. Set ``record=True`` to retain the rows.
* For ``sklearn``, set ``record=True`` to inspect ``requests()``, recover the
  flattened outputs with ``prefix()`` or replay a prediction. A replay checks
  each request, including its features and simulation time. Keep the
  estimator bound when comparing policies that can change the requests.

A realization freezes one input. An extra draw beyond the prefix fails.
To reproduce an entire trial, preserve its other inputs, settings and seed
as well. See :doc:`../guides/debugging`.

How trials use sources
----------------------

Random streams and common random numbers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For ``dist`` and ``generated``, PyCimba derives a stream from the replication
seed and the field's path, such as ``network.facilities[2].demand``.
Drawing more service times leaves the arrival stream unchanged.

* With the default common seeding, the same source and stream see the
  same seed for replication *r* at every design point. This lets you
  compare policies on the same inputs. See :doc:`experiments`.
* Set a stable ``tag`` to preserve draws across field renames. Use distinct
  tags for independent streams. To model dependence between series, use
  ``generated(..., columns=("north", "south"))`` and sample them jointly.
* For a fitted predictor, model uncertainty with a separate residual input.
  An indexed residual stays with a job when the order changes. For internal
  randomness such as routing coin flips, :mod:`cimba.random` draws from the
  trial's default stream.

.. _when-a-finite-source-runs-out:

When a path runs out
~~~~~~~~~~~~~~~~~~~~

A trace or generated path has a finite length. Set ``on_exhausted`` on
the source to choose what happens at the next read.

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Policy
     - Effect
   * - ``"fail"`` (default)
     - Fail the trial and report which input ran out.
   * - ``"wrap"``
     - Start at the first value again. Use this for a repeating cycle.
   * - ``"end_trial"``
     - End the trial successfully and run the ``on_end`` hooks.
   * - ``"extend"``
     - For a prefix-stable generator, grow the path and retry the trial.

For a finite ``Series`` window, PyCimba rejects a ``"fail"`` trace that is
too short when creating the experiment. A realized prefix can be shorter
because the original trial may have read only part of the window.

Transparent extension
^^^^^^^^^^^^^^^^^^^^^

A generator is **prefix-stable** if asking for more values with the same
random stream preserves every earlier value. To enable extension, set
both ``prefix_stable=True`` and ``on_exhausted="extend"`` on ``generated``.
See :ref:`how to test this property <generated-extension>`.

PyCimba grows the path to twice its length or the required position,
whichever is larger, up to ``max_length``. It checks the entire old prefix
and retries the affected trial with the original seed. The default ceiling
is the larger of the initial length and :data:`cimba.inputs.DEFAULT_MAX_LENGTH`
(1,048,576 positions per column). A request over the limit fails.
``record.extended`` counts extensions per trial and ``results.meta.extensions``
counts them across the run.

Where rows are generated
~~~~~~~~~~~~~~~~~~~~~~~~

Python prepares generated paths before native workers run. Trials can
share a read-only row when the source object, stream, seed and requested
length match. A finite series window includes warm-up and cool-down.
PyCimba can split replications into chunks to fit ``run(input_memory=...)``
(default 1 GiB). A reproducible generator gives the same values either way.

Spawned models and inputs
~~~~~~~~~~~~~~~~~~~~~~~~~

A spawned model can take an existing input from its owner, for example
``cb.spawn(Order, lead_time=self.lead_time)``. It gets its own cursor and
uses its declared time step, origin or index bound. A distribution gets
a separate stream based on the trial seed and spawn order. A trace or
generated path starts again at the first value. A predictor uses the same
fitted model, with the copy identified by ``spawn`` in the owner's record.
To share job identity and account for reads on the owner, pass a ``cb.Ref``
and look up ``work[case_id]`` on the owner.
