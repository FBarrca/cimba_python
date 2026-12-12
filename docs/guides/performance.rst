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
For example, 1,024 eight-day bootstrap rows require 64 KiB. A sequential
bootstrap starts at 1,024 positions per row and grows on demand.
``record=True`` retains actual external rows for replay, increasing result
memory independently of the cache.

.. code-block:: python

   experiment.run(input_memory=256 * 2**20)   # 256 MiB of input rows at a time

The row cache shares one budget across all trees. Temporary arrays inside
generators, longer rows during retries, trial blocks and results can raise
peak memory above this limit. A single-tree run split into multiple chunks
reports their count in ``results.meta.chunks``. Structural sweeps report
the number of trees in ``results.meta.variants``.

Many structural variants
------------------------

Because compiled code depends only on classes, building 50 differently wired
networks from the same classes compiles nothing new after the first. Loop
over variants freely.
