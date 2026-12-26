Run big experiments fast
========================

PyCimba runs model code natively and trials in parallel, so most models
are fast without tuning. When experiments get large, these are the levers.

Use all cores (the default)
---------------------------

``run()`` uses every core. Limit it with ``run(workers=n)`` on a shared
machine. Results don't depend on ``workers``, so pick whatever is convenient.

Compile once
------------

The first ``run()`` compiles the model classes it needs. Keep your notebook
kernel alive between experiments or run several experiments in one Python
process. Define each class once. Creating a fresh class inside a loop gives
every iteration a new compilation key. Use parameters or sweeps to vary
values between instances.

For a large model, time the first result and repeated runs separately.
``results.meta.compile.wall_time`` covers preparation of the selected trees,
including compilation, in seconds. ``results.meta.compile.misses`` counts
newly compiled classes. A class with many independent methods can take
longer to compile than several classes that inherit the same methods.
``only(trials=[…])`` prepares just the trees those trials select.

Keep the hot loop lean
----------------------

* If a single process handles every step and nothing depends on the
  simulation clock, use a :ref:`finite loop without a hold <fixed-step-loop>`
  to avoid scheduling a wakeup at every step.
* Prefer in-trial summaries (``mean_level()``, ``sample_mean()``) to
  captures. Capture only what you're investigating.
* Leave ``cb.log`` calls in place but disabled; they are cheap when off.
* Bind recorded or resampled data as inputs rather than reading large
  module-level arrays by index. Rows are replayed from compact per-replication
  buffers.

Size replications and windows deliberately
------------------------------------------

The width of a confidence interval shrinks with the square root of the
number of replications. Use a pilot run to estimate the standard deviation,
then pick the replication count for the precision you need. For steady-state
questions, a long window with fewer replications is often cheaper than many
short ones, but you need a warmup long enough to forget the empty start.

Common random numbers can improve precision when the paired outcomes are
positively correlated. Compare designs within one experiment or across
experiments with the same seed, and use :meth:`~cimba.Samples.compare`.

After a full run, the experiment keeps the derived seeds for reuse.
Common seeding takes eight bytes per replication. Independent seeding
takes eight bytes per trial. Each result owns its own seed grid.

Summarizing a large design
--------------------------

Use ``cost.mean()`` when you only need point means. If you also need counts,
standard deviations or standard errors, compute ``summary = cost.summary()``
once and reuse it. Requesting ``summary.confidence_interval(.95)`` then uses
the summary vectors without rereading the replication matrix. To obtain
several percentiles together, use ``cost.quantile([.05, .5, .95])`` so each
row is sorted once. ``cost.compare(a=0, b=1)`` only reads the selected rows.

Memory for data-driven inputs
-----------------------------

``input_memory`` (1 GiB by default) limits the initial generated rows per
chunk. For example, two independent points that each need one row of 32
float64 values require ``2 × 32 × 8 = 512`` bytes per replication. Points
that share the same source, stream and seed can use the same row.
Lowering the limit splits replications into smaller chunks.
A generated joint panel counts once per distinct request and seed, at
``length × columns × 8`` bytes, including any unused columns. A batch
generator can share setup across all missing seeds in a chunk.

Let a finite ``Series`` or ``IndexedInput`` supply the horizon where possible.
For example, 1,024 eight-day generated rows require 64 KiB. A sequential
input requires an explicit initial length.
``record=True`` retains actual external rows for replay, increasing result
memory independently of the cache.

.. code-block:: python

   experiment.run(input_memory=256 * 2**20)   # 256 MiB of input rows at a time

The row cache shares one budget across all trees. Temporary arrays inside
generators, longer rows during retries, trial blocks and results can raise
peak memory above this limit. A single-tree run split into multiple chunks
reports their count in ``results.meta.chunks``. Structural sweeps report
the number of trees in ``results.meta.variants``.

For repeated runs, reuse the same ``Experiment``. Python calls your
``inputs.generated`` function to prepare missing rows before native
execution. When all the inputs fit in one chunk and share a seed order,
PyCimba can reuse both the rows and their assignment to trials. The native
workers still make every prediction from the current state of each trial.

Many structural variants
------------------------

Because compiled code depends only on classes, building 50 differently wired
networks from the same classes compiles nothing new after the first. Loop
over variants freely.

.. _sklearn-simpy-benchmark:

Scikit-learn and LightGBM in PyCimba and SimPy
----------------------------------------------

How long does it take to simulate 30,000 routes with a prediction at
each stop? The benchmark uses fixed 12-minute drives and 12 stops per route.
With 16 workers, the full experiment
took **49.05 ms in PyCimba and 2.50 s in SimPy**. Both implementations
produced identical missed deliveries, overtime and cost for every route.

Both experiments make **360,000 predictions**, with different amounts
of simulation work per prediction.

* The one-day parcel benchmark compares three
  booking thresholds over 120,000 days each. It makes one linear regression
  prediction at noon and outsources everything left at closing.
* The van compares three departure times over 10,000 routes each.
  Each route makes 12 logistic regression predictions. Each delivery
  outcome changes the arrival time used for the next prediction.

.. csv-table:: Median time for the full experiment over three warm runs
   :header: "Example", "Workers", "PyCimba + ONNX", "SimPy + scikit-learn", "Speedup"
   :widths: 24 12 23 26 15

   Parcel forecast, 1, 520.34 ms, 17361.89 ms, 33.4×
   Parcel forecast, 8, 138.28 ms, 2975.98 ms, 21.5×
   Parcel forecast, 16, 112.14 ms, 2230.97 ms, 19.9×
   Delivery classifier, 1, 386.29 ms, 18460.78 ms, 47.8×
   Delivery classifier, 8, 62.91 ms, 3159.77 ms, 50.2×
   Delivery classifier, 16, 49.05 ms, 2498.35 ms, 50.9×

Moving from 8 to 16 PyCimba workers saved about 26 ms for the depot and
14 ms for the van. The depot starts 12 times as many trials and collects
12 times as many sets of outputs. Equal prediction counts can still lead
to different simulation times.

LightGBM regression and classification
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

We repeated both experiments with 50 boosted trees per model and at most
seven leaves per tree. The regressor uses the same morning counts as the
linear model. We recompute its forecast errors on the same held-out days.
The binary classifier estimates the probability of a missed delivery
from the arrival time.

.. csv-table:: LightGBM median time over three warm runs
   :header: "Example", "Workers", "PyCimba + ONNX", "SimPy + LightGBM", "Speedup"
   :widths: 24 12 23 26 15

   Parcel forecast, 1, 556.23 ms, 11748.55 ms, 21.1×
   Parcel forecast, 8, 139.45 ms, 2039.25 ms, 14.6×
   Parcel forecast, 16, 114.67 ms, 1609.92 ms, 14.0×
   Delivery classifier, 1, 621.91 ms, 8714.03 ms, 14.0×
   Delivery classifier, 8, 103.26 ms, 1477.74 ms, 14.3×
   Delivery classifier, 16, 75.78 ms, 1196.46 ms, 15.8×

SimPy calls LightGBM's Python ``Booster.predict`` with one thread per
worker. For PyCimba we pass the same booster to
:ref:`cb.inputs.sklearn <lightgbm-inputs>`, which exports it with
``onnxmltools``. Before timing, the benchmark
checks predictions against LightGBM for every possible morning count
and arrival minute. Small floating-point differences in predictions
didn't change any simulated outcome in these runs.

These are small, single-feature models. The timings measure simulation
speed with these models. Larger trees, additional features and other
prediction APIs can change the comparison.

What the timings include
^^^^^^^^^^^^^^^^^^^^^^^^

PyCimba workers evaluate the converted estimator through ONNX Runtime's
C API. SimPy runs one environment per trial and calls the same fitted
estimator's ``predict`` or ``predict_proba`` method in Python. Both make
individual predictions without batching or caching. The speedup compares
the two complete implementations, so it includes differences in both
simulation and inference.

PyCimba draws morning volumes and random numbers for delivery attempts
during the run. The depot samples a forecast error for each day before
timing. Warm runs reuse those errors across the three thresholds.
SimPy receives the same draws in advance. The timer includes collecting
results and, for parallel SimPy runs, sending work to and receiving
results from a running process pool. Training, conversion, compilation,
pool startup and result checks are outside the timer. All three outputs
matched exactly for every trial in both examples.

Reproduce the comparison
^^^^^^^^^^^^^^^^^^^^^^^^

Run the :download:`benchmark script <../../benchmark/sklearn_tutorials.py>`
from the repository root with the following command.

.. code-block:: bash

   OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
     uv run --locked --extra sklearn --with simpy==4.1.2 \
     python -m benchmark.sklearn_tutorials --workers 1 8 16 --repeats 3

These measurements used an AMD Ryzen 7 9700X (8 cores, 16 threads)
on Linux with Python 3.11.13, PyCimba 0.12.0, scikit-learn 1.9.1,
ONNX Runtime 1.32.0 and SimPy 4.1.2. Other estimators and hardware
can give different results.

To repeat the LightGBM comparison, include the training library
and select ``--lightgbm``.

.. code-block:: bash

   OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
     uv run --locked --extra sklearn --with simpy==4.1.2 \
     --with lightgbm==4.7.0 \
     python -m benchmark.sklearn_tutorials --lightgbm --workers 1 8 16 --repeats 3

When a lookup table can replace repeated predictions
----------------------------------------------------

In the van benchmark every arrival is an integer
number of minutes after 14:00. Even with the latest departure and the
longest possible service at every stop, the route ends before 20:00.
The classifier uses just that minute, so we can evaluate the entire
range once. For the fitted scikit-learn classifier, prepare the table
before the experiment.

.. code-block:: python

   minutes = np.arange(361)[:, None]
   probabilities = classifier.predict_proba(minutes)[:, 1]
   van.table = cb.Array(probabilities.tolist())

Declare ``table: cb.Array[float] = cb.Array(361)`` on the model. In the
process, read ``self.table[minute]`` at each arrival and compare it with
a fresh uniform draw. The driver still reaches the next stop earlier
after a missed delivery. Only the probabilities are precomputed.

We tested this approach with the LightGBM classifier above. Its binary
``Booster.predict(minutes)`` returns the positive-class probabilities
directly. The :download:`long-run benchmark <../../benchmark/long_routes.py>`
runs 1,024 replications of 168 days with 12 stops per day. The van
leaves at 16:00 every day. Across 2,064,384 stops, total misses and
overtime matched in every replication.

.. csv-table:: Median time over three warm runs, excluding table preparation
   :header: "Workers", "Live ONNX", "Table lookup", "Speedup"

   1, 3424.22 ms, 121.97 ms, 28.1×
   16, 447.86 ms, 11.88 ms, 37.7×

Use this approach when the model stays fixed and the possible inputs
form a small, known set. If arrival times are continuous, rounding to
the nearest minute changes the model. If the classifier also uses
other features, the table must cover every possible combination.
Keep live inference when that would require too much memory or when
you need to record prediction requests for replay.
