Run big experiments fast
========================

Cimba Python runs model code natively and trials in parallel, so most models
are fast without tuning. When experiments get large, these are the levers.

Use all cores (the default)
---------------------------

``run()`` uses every core. Limit it with ``run(workers=n)`` on a shared
machine. Results don't depend on ``workers``, so pick whatever is convenient.

Compile once
------------

The first ``run()`` of a class compiles it, typically about a second per
class. After that, the class is cached for the life of the Python process,
whatever you change about the configuration. In a notebook, keep the kernel
alive between experiments. In scripts, run several experiments in one process
rather than one process per experiment. ``results.meta.compile`` shows the
compile time of each run.

Keep the hot loop lean
----------------------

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

Common random numbers are free precision: compare designs *within* one
experiment, or across experiments with the same seed, and use
:func:`~cimba.analysis.compare`.

Memory for data-driven inputs
-----------------------------

Rows for resampled and fitted inputs are generated per replication and shared
across design points. If all replications' rows won't fit in
``input_memory`` (1 GiB by default), replications are processed in chunks
automatically, with identical results. Lower the limit to reduce peak memory:

.. code-block:: python

   experiment.run(input_memory=256 * 2**20)   # 256 MiB of input rows at a time

``results.meta.chunks`` reports how many chunks were used.

Many structural variants
------------------------

Because compiled code depends only on classes, building 50 differently wired
networks from the same classes compiles nothing new after the first. Loop
over variants freely.

Bulk captures and repeated evaluations
--------------------------------------

``Dataset.record_many(values)`` appends a numeric tuple or a contiguous 1-D
float64 NumPy array in one native call. ``Dataset.reserve(n)`` reserves room
for at least ``n`` samples without changing the count. Both retain the scalar
``record`` ordering and min/max behavior, including NaNs. Tuple writes use
stack storage; they do not allocate a temporary NumPy array for each event.

Capture arrays are read-only views with an owner that releases the native
capture allocation after its last surviving view is collected. A slice can
outlive its ``Results`` object. Retaining one slice keeps that trial's captures
alive; copy a small slice if you need to release the rest. The engine still
copies entity datasets once at trial teardown; the second NumPy copy is removed.

An existing experiment accepts per-run scalar, input and same-length array
bindings, without changing its saved design or previous results::

    result = experiment.run(
        seed=43,
        bindings={(model, "service_time"): 2.0},
    )

Structural fields and array length changes require a new experiment. Overrides
currently require a fixed model structure. ``meta.capture_wall_time`` reports
the NumPy handoff separately from native execution.

Working calendars
-----------------

``cimba.calendars.WorkingCalendar.from_intervals(intervals, period=604800.0)``
constructs a deterministic repeating calendar from disjoint ``(start, end)``
intervals. Its compiled methods are ``next_available(time)``,
``add_work(time, duration)`` and ``work_between(start, end)``. Prefix totals skip
whole periods and locate the finishing interval with binary search. Negative
finite times are supported; a positive duration ending exactly at a shift end
returns that end, while zero duration at a shift end advances to the next shift.

Intervals are elapsed seconds in a caller-defined coordinate system. Time zones,
holidays, staffing capacity and probabilistic availability belong in adapters;
the calendar primitive does not sample random numbers or change resources.
