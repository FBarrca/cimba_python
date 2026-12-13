Choose and check an input model
===============================

Choose the input by asking what assumptions the experiment needs to preserve.
Timing, case identity and cross-series dependence are separate decisions.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - What needs to be preserved?
     - Source
   * - A specific observed or forecast path
     - ``inputs.trace(values)``
   * - A parametric family
     - Estimate externally and bind ``inputs.dist.*``
   * - The empirical frequency of each observation
     - ``inputs.generated(demand)``
   * - Local serial dependence
     - ``inputs.generated(stationary(history, 7))``
   * - Co-movement across several observed series
     - ``inputs.generated(stationary(panel, 7), columns=names)``
   * - Predictions based on the current state
     - ``inputs.sklearn(fitted)``
   * - Forecast paths, custom resampling or an external simulator
     - ``inputs.generated(provider)`` with optional named columns

.. _bootstrap-recipes:

External bootstrap recipes
--------------------------

Keep the sampling rule in your application. These examples assume a
nonempty, finite NumPy history. Copy it before binding if the original
data may change. The examples use a finite daily series, so PyCimba
supplies the number of days.

**Independent draws** preserve empirical frequencies in expectation and
discard time order. A trace would replay the same observations every time.

.. code-block:: python

   import numpy as np
   from cimba import inputs

   history = np.array([14, 11, 12, 9, 15, 20, 17])

   def demand(rng, n):
       return rng.choice(history, size=n)

   shop.demand = inputs.generated(demand)

**Stationary bootstrap** draws a random starting day and a geometric block
length, wrapping at the end of the history. Choose the mean block length
using domain knowledge and checks on held-out data.

.. literalinclude:: ../../tutorial/multi_echelon_inventory.py
   :pyobject: stationary

.. code-block:: python

   shop.demand = inputs.generated(stationary(history, mean_block=3))

**Joint bootstrap** uses that same function on a matrix with one row per
date. Align dates first. Sampling entire rows preserves the association
between sites within each day. Bind both columns from one call.

.. code-block:: python

   panel = np.column_stack((north_history, south_history))
   names = ("north", "south")
   paths = inputs.generated(stationary(panel, 7), columns=names, tag="regions")
   north.demand, south.demand = paths["north"], paths["south"]

For independent sites bind separate single-column generators with distinct
streams. For a sequential input or unbounded window, set an initial length.
These recipes preserve the prefix when asked for a longer path from the
same seed, so you can also opt into extension.

.. code-block:: python

   clinic.gaps = inputs.generated(stationary(gaps, 7), length=1024,
                                  prefix_stable=True, on_exhausted="extend")

Pass a dataset version and sampling parameters in ``metadata`` for provenance.
Use ``record=True`` to keep generated rows independently of the source data.
See :doc:`custom_sources` for batching and replay.

Fit once and sample in C
-------------------------

For positive service times, this example fixes the gamma location at zero
and estimates shape and scale with SciPy. Pass those parameters to PyCimba
and each trial draws on its native input stream. SciPy is needed for this
estimation step only.

.. literalinclude:: ../../tutorial/input_scenarios.py
   :language: python
   :start-at: def gamma_service(
   :end-before: def seasonal(

.. code-block:: python

   from cimba import inputs

   model.service_time = gamma_service(service_times)

Check the parameterization. For example, ``inputs.dist.exponential`` takes a
mean, and ``inputs.dist.lognormal`` takes the mean and standard deviation of
the underlying normal. Use :doc:`custom_sources` when a fitted distribution
has no matching native sampler.

Forecast new paths
------------------

In :doc:`../tutorial/forecasting` we test three replenishment rules
against the same sampled orders. In :doc:`../tutorial/joint_forecasting`
we draw pairs of forecast errors to preserve the link between two depots.

The examples below use statsmodels. The first repeats the last seasonal
cycle, holds the trend level fixed, and resamples centered residuals. The
second conditions an AR(1) forecast on the last observation and resamples
innovations one step at a time. Both fit once before the simulation.

.. literalinclude:: ../../tutorial/input_scenarios.py
   :language: python
   :start-at: def seasonal(
   :end-before: def fitted_examples(

.. code-block:: python

   seasonal_source = inputs.generated(seasonal(history, period=7, horizon=28),
                                      length=28, tag="next-month")
   ar_source = inputs.generated(Autoregression(history), tag="ar1", length=28)
   shop.demand = cb.sweep(seasonal_source, ar_source)

``Forecast`` is defined in :doc:`custom_sources`. Run
``python -m tutorial.input_scenarios --fitting`` with SciPy and statsmodels
installed in your project to compare these generators. Choose the forecast origin, trend,
season and any constraints on the output for your own data. Evaluate on
held-out observations, especially if policies react to extreme values.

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

   moving = inputs.generated(Blocks(history, block=7), length=28)
   circular = inputs.generated(Blocks(history, block=7, circular=True), length=28)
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
   observed = record.prefix(0, 0)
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

See :doc:`../tutorial/inventory` for a joint bootstrap example. Input
checks belong in your application, where you can select the right targets
and diagnostics for your data.

Choosing block lengths
----------------------

Block bootstraps keep the dependence *within* a block and break it between
blocks. Longer blocks keep more structure but give less variety. A common
starting point is a mean block of about *n*\ :sup:`1/3` for *n* observations
(22 for 10,000 days). Then check that the sample autocorrelation matches
at the lags that matter to your model.

Let the study decide
--------------------

When two input models are both plausible, run both and see whether the
answer changes. See :doc:`comparing`.
