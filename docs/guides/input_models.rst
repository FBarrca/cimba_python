Choose and check an input model
===============================

Start with the decision your simulation will support. Would it change
if arrivals clustered together, two sites had a busy day at once, or
a late departure made a trip slower? Check the property that matters
before comparing policies.

.. list-table::
   :header-rows: 1
   :widths: 30 70
   :class: input-choices

   * - Source
     - What to check
   * - :ref:`dist <input-dist>`
     - Does the fitted distribution give plausible typical and extreme values?
   * - :ref:`trace <input-trace>`
     - Are the observations in the right order, units and time window?
   * - :ref:`generated <input-generated>`
     - Does a new path preserve the timing and dependence you need?
   * - :ref:`sklearn <input-sklearn>`
     - Are all features available at prediction time, in training order?

Use :doc:`../concepts/inputs` for a first example of each source.
Replay and resampling use the core package. The fitting and statistical
checks use SciPy and statsmodels. For older input helpers, see the
:doc:`migration guide <../migration>`.

.. _fit-once-and-sample-in-c:

Fit a distribution for ``dist``
-------------------------------

For positive service times, fix the gamma location at zero and estimate
shape and scale with SciPy. Pass those parameters to PyCimba. Each worker
draws service times on the input's own stream.

.. code-block:: python

   from cimba import inputs

.. literalinclude:: ../../tutorial/input_scenarios.py
   :language: python
   :pyobject: gamma_service

.. code-block:: python

   service_times = [1.8, 2.7, 2.4, 3.9, 1.1, 2.2, 4.5, 2.1]
   service = gamma_service(service_times)
   print(service.describe()["parameters"])

Check the units and parameterization. For example, ``inputs.dist.exponential``
takes a mean and ``inputs.dist.lognormal`` takes the mean and standard
deviation of the underlying normal. See the
:ref:`distribution catalogue <input-distributions>`.

.. _external-bootstrap-recipes:
.. _bootstrap-recipes:

Replay with ``trace`` or resample with ``generated``
----------------------------------------------------

A fixed trace makes a useful baseline. Replaying a known week should
reproduce its total. To vary demand between replications, decide which
properties of the history to preserve. Keep the observations fixed
while the study runs.

.. code-block:: python

   from dataclasses import dataclass

   import numpy as np
   import cimba as cb
   from cimba import inputs

.. literalinclude:: ../../tutorial/input_scenarios.py
   :pyobject: Week

**Independent draws** reproduce empirical frequencies in expectation
and discard time order. Compare them with the original week. The daily
series and the seven-day window supply the path length.

.. code-block:: python

   history = np.array([14, 11, 12, 9, 15, 20, 17])

   def demand(rng, n):
       return rng.choice(history, size=n)

   shop = Week()
   shop.demand = cb.sweep(inputs.trace(history), inputs.generated(demand))
   week = cb.Window(duration=7)
   results = cb.Experiment(shop, window=week, replications=32, seed=8).run()
   assert np.all(results[shop].total[0] == history.sum())
   print(results[shop].total[1])

**Stationary bootstrap** keeps stretches of consecutive days. Draw a
random starting day and a geometric block length, wrapping at the end of
the history. Check the choice of mean block length on held-out data.

.. literalinclude:: ../../tutorial/multi_echelon_inventory.py
   :pyobject: stationary

.. code-block:: python

   shop.demand = inputs.generated(stationary(history, mean_block=3))

**Joint bootstrap** keeps observations from the same day together.
Align dates before building the matrix. Use the same sampler on whole
rows, then bind the columns from one call.

.. code-block:: python

   south_history = [9, 6, 8, 4, 7, 14, 11]
   panel = np.column_stack((history, south_history))
   paths = inputs.generated(stationary(panel, mean_block=3),
                            columns=("north", "south"), tag="regions")
   north, south = Week(), Week()
   north.demand = paths["north"]
   south.demand = paths["south"]

The :doc:`inventory tutorial <../tutorial/inventory>` runs a network
with several sites. To make sites independent, use separate generators
with distinct streams.

For a sequence or an unbounded series, choose an initial length. The
sampler above preserves the prefix when asked for a longer path from
the same random stream. This lets you opt into extension.

.. code-block:: python

   gaps = np.array([2, 1, 3, 4])
   arrivals = inputs.generated(stationary(gaps, mean_block=2), length=64,
                               prefix_stable=True, on_exhausted="extend")

Pass a dataset version and sampling parameters in ``metadata`` for
provenance. Set ``record=True`` to keep generated rows independently of the
source data. See :doc:`custom_sources` for batching and replay.

Choosing block lengths
~~~~~~~~~~~~~~~~~~~~~~

Block bootstraps keep the dependence *within* a block and break it between
blocks. Longer blocks keep more structure but give less variety. A common
starting point is a mean block of about *n*\ :sup:`1/3` for *n* observations
(22 for 10,000 days). Then check that the sample autocorrelation matches
at the lags that matter to your model.

Forecast new paths
------------------

In :doc:`../tutorial/forecasting` we test three replenishment rules
against the same sampled orders. In :doc:`../tutorial/joint_forecasting`
we draw pairs of forecast errors to preserve the link between two depots.

The examples below use statsmodels. The first repeats the last seasonal
cycle, holds the trend level fixed, and resamples centered residuals. The
second conditions an AR(1) forecast on the last observation and resamples
innovations one step at a time. Both fit once before the simulation.
Continue with the imports and ``Week`` model above.

.. literalinclude:: ../../tutorial/input_scenarios.py
   :pyobject: Forecast

.. literalinclude:: ../../tutorial/input_scenarios.py
   :language: python
   :start-at: def seasonal(
   :end-before: def fitted_examples(

.. code-block:: python

   days = np.arange(70)
   noise = np.random.default_rng(42).normal(size=len(days))
   training = 15 + np.sin(2 * np.pi * days / 7) + noise
   seasonal_source = inputs.generated(seasonal(training, period=7, horizon=7))
   ar_source = inputs.generated(Autoregression(training))
   shop.demand = cb.sweep(seasonal_source, ar_source)
   forecasts = cb.Experiment(shop, window=week, replications=32, seed=8).run()
   print(forecasts[shop].total.mean())

Run ``python -m tutorial.input_scenarios --fitting`` from a checkout with
SciPy and statsmodels installed to compare these generators. Choose the
forecast origin, trend, season and any constraints on the output for
your data. Evaluate on held-out observations at the relevant horizon.

Custom resampling
-----------------

The same tutorial includes application-level replacements for the removed
fixed-block, circular, wild and intermittent helpers. Each object implements
``generate(rng, length)``.

.. literalinclude:: ../../tutorial/input_scenarios.py
   :language: python
   :start-after: # code. These small examples
   :end-before: def gamma_service(

.. code-block:: python

   moving = inputs.generated(Blocks(history, block=3), length=28)
   circular = inputs.generated(Blocks(history, block=3, circular=True), length=28)
   fitted = np.full(history.shape, history.mean())
   wild = inputs.generated(Wild(fitted, history - fitted), length=len(history))
   intermittent = inputs.generated(Intermittent(history), length=28)

The wild example keeps residuals at their original positions. Use it for
in-sample perturbations. The occurrence model assumes nonnegative data and
begins from the last observed state. These choices affect the generated paths.

Check input paths externally
----------------------------

Validate the properties that affect the decision. For example, compare
typical demand and unusually high demand against held-out observations.
Run the generator yourself with a separate random stream or inspect the
inputs from an experiment. A recorded prefix gives you the values through
the last position used by that trial.

.. code-block:: python

   import numpy as np

   record = results[shop].demand
   observed = record.prefix(1, 0)  # First resampled week
   for path in (history, observed):
       print(np.mean(path), np.quantile(path, [.5, .95, .99]))

For time series, inspect individual paths so that a replication boundary
does not create an artificial transition. If your application uses
statsmodels, it can compare autocorrelations and partial autocorrelations
directly. Choose lags supported by the path length.

.. code-block:: python

   from statsmodels.tsa.stattools import acf, pacf

   for path in (history, observed):
       if len(path) > 20 and np.std(path) > 0:
           print(acf(path, nlags=10), pacf(path, nlags=10))

For an empirical distribution comparison, SciPy's
``scipy.stats.ks_2samp(history, observed).statistic`` measures the maximum
distance between the two empirical distribution functions. Serial dependence
or overlapping observations can invalidate the usual independent-sample
p-value. Evaluate forecasts against data held out at the correct horizon.

For related series, keep the same replication and case IDs when examining
co-movement. This example computes correlation on the jobs used by two
policies. It counts the shared inputs only once.

.. literalinclude:: ../../tutorial/input_scenarios.py
   :pyobject: job_correlation

.. code-block:: python

   from tutorial.input_scenarios import compare_orders, job_correlation

   out = compare_orders()
   print(job_correlation(out))
   print(out.late.compare(a=0, b=1).difference)

Check predictions from ``sklearn``
----------------------------------

When a prediction depends on the state reached during the trial, use
``inputs.sklearn(fitted, record=True)``. Inspect the feature rows with
``record.requests(point, replication)`` and give those rows to the same
fitted estimator. Compare results near decision thresholds, where a small
rounding difference can change a policy's action.

See :ref:`the conversion check <input-prediction-check>` for a worked
regression example and :doc:`../tutorial/rush_orders` for class probabilities.

Let the study decide
--------------------

When two input models are both plausible, run both and see whether the
answer changes. See :doc:`comparing`.
