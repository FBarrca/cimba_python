The input-modeling pillar
=========================

Input modeling, meaning where the variability in a simulation comes from, is
one of the two pillars of Cimba Python, alongside the modeling language. It
spans both sides of the native boundary: ``cimba.inputs`` describes sources
in Python, and ``inputs.c`` serves their values to running trials.

.. raw:: html
   :file: ../static/diagrams/input_pillar.svg.html

The design goals
----------------

1. **Source-agnostic model code.** Model code says *what* it consumes
   (``self.demand.now()``), never how the values are produced. Changing the
   source changes values only, never compiled code.
2. **Data as a first-class citizen.** Recorded traces and resamples are as
   easy to use as a textbook distribution, and are checked, fingerprinted and
   recorded in the results.
3. **Synchronized randomness.** Each input has its own stream, so common
   random numbers stay aligned per input, and one input's consumption never
   shifts another's values.
4. **No sizing by hand.** Users never choose row lengths; running out is
   handled by explicit, deterministic policies.
5. **No Python in the hot loop.** Reading an input in a trial is one C
   call, whatever the source.

Where values come from
----------------------

.. list-table::
   :header-rows: 1
   :widths: 16 34 25 25

   * - Source kind
     - Values produced
     - Random stream
     - Finite?
   * - distribution
     - In the trial, by ``inputs.c``, one per read
     - Per slot, seeded from trial seed ⊕ hash(tag or path)
     - Never
   * - trace
     - The recorded array, shared read-only by all trials
     - None
     - Yes: ``fail``, ``wrap`` or ``end_trial``
   * - resample, fitted
     - On the host, one row per distinct request
     - ``trace_rng(trial seed, tag or path)``
     - Rows are extended on demand (``extend``)

Each generated row is identified by its source object, resolved stream tag,
trial seed and length. Common seeding lets points share rows. Independent
seeding usually needs one per trial. Repeated explicit seeds can share rows
too. A row owns its array and the address used to bind it.

``RowSchedule`` groups consecutive replications into chunks, counting the
distinct initial rows each selected point uses. A single replication must
fit in ``input_memory``. A least-recently-used cache shares the same byte
limit across the experiment's trees. An active chunk pins its rows even if
the cache evicts them. Larger rows needed during retries, temporary
generator matrices, trial blocks and result arrays also consume memory.

Why not resample inside the trial? Block, joint and model-based resampling
need structure (blocks, shared indices, fitted AR models) that is natural in
NumPy and awkward in compiled trial code. Generating rows outside the trial
and replaying them inside keeps both sides simple, and the results are exact
and reproducible either way. Distributions are the one kind of source drawn
inside the trial: they're cheap, infinite and need no data.

The input slot
--------------

Every ``Input``/``Series`` field occupies a fixed-size ``InputSlot`` in its
model's record:

.. code-block:: c

   typedef struct cpy_input_slot {
       uint32_t kind;             /* 1 distribution, 2 rows, 3 empty            */
       uint32_t policy;           /* fail, wrap, end_trial, extend             */
       uint32_t distribution;     /* which distribution, for kind 1            */
       uint32_t status;           /* ok, failed, exhausted                     */
       double   parameters[4];    /* distribution parameters                   */
       uint64_t stream_state[4];  /* this input's own random stream            */
       const double *data;        /* row / trace / categorical tables          */
       uint64_t length, cursor;   /* row length and read position              */
       double   step, origin;     /* Series bucket geometry                    */
       int64_t  last_bucket;
       double   last_value;
       double  *history;          /* remembered buckets of distribution series */
       uint64_t history_capacity;
   } cpy_input_slot;

Compiled model code holds a handle to its slot. ``next()``, ``now()`` and
``at(t)`` each compile to one call (``cpy_input_next``, ``cpy_series_now``,
``cpy_series_at``) that dispatches on ``kind``. The compiled code is
identical whatever source is bound. After the call, the handle checks the
slot's status. Anything other than OK abandons the trial, and the runner
reads the slot to decide what happened.

Streams
-------

A distribution slot's ``stream_state`` is seeded on the host, when the block
is bound, from the trial seed XOR a hash of its tag. Only a tag of
``None`` selects the input's canonical path. The empty string is a valid
distribution stream name. The
generator is a small, fast 256-bit-state PRNG private to ``inputs.c``, so
input streams never interact with the engine's default stream (used by
``cimba.random``) or with each other.

Row sources are seeded by ``trace_rng(trial_seed, tag)``. A missing or
empty tag selects the input's path. For members of a ``bootstrap.joint``
panel, the generator draws stationary indices once for each requested
stream, seed and length in the batch. It gathers the requested columns and
discards the indices. Diagnostics use the same generated columns for
marginal checks and correlations.

Spawned models receive a *copy* of their spawner's slot.
``cpy_model_input_bind`` (in ``spawn.c``) re-seeds it from the trial seed and a
per-trial spawn counter, and resets its cursor and history. A spawned
distribution input gets its own deterministic stream, independent of worker
scheduling. A spawned row input replays the same row from its start.

Series buckets
--------------

A series maps time to a bucket, ``floor((t - origin) / step)``:

* for **rows**, bucket *k* is ``data[k]``, and the cursor records the
  highest bucket read plus one (reported as ``consumed``);
* for **distributions**, buckets are drawn in order and remembered in the
  slot's ``history``. Reading bucket 10 first draws buckets 0–10, so bucket
  *k* has the same value however the model accesses it, and ``at()`` can look
  back.

When the window is finite, the host computes the number of buckets it
needs, ``ceil((warmup + duration + cooldown − origin) / step)``, and
uses the greater of that count, one and the initial length hint. A source
maximum caps this length. A ``"fail"`` trace that is too short is
rejected when the experiment is created.

Exhaustion and extension
------------------------

When a row slot runs past its end, its policy decides:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Policy
     - In ``inputs.c``
   * - ``wrap``
     - Continue from ``data[cursor % length]``.
   * - ``fail``
     - Set status *failed*. The trial is abandoned and the reason names the
       input and the number of values consumed.
   * - ``end_trial``
     - Call ``cpy_end_trial()``: clear the event queue and end the calling
       process. The ``on_end`` hooks run and the trial succeeds.
   * - ``extend``
     - Set status *exhausted*. The trial is abandoned with status
       ``EXHAUSTED``, to be rerun.

After a native call, ``experiments.retries`` handles trials that requested
an extension.

1. It finds the exhausted slot. For a spawned clone, it selects every
   generated row source bound at that design point.
2. It regenerates each row at **twice** the length using the **same** seed
   and stream. Each slot allows six doublings. A request past that limit or
   the source's ``max_length`` records a trial failure.
3. It checks that each new row starts with the entire old row and raises
   an exception if the source violates prefix stability.
4. It resets the affected blocks at their existing addresses and restores
   their original seeds and all extended rows. Adjacent exhausted trials
   share one native call.

Because the rerun sees exactly the same values up to the old end, the
extended trial's result is **identical** to the result it would have had
with a long enough row from the start. Extension changes cost, never
results.

Provenance
----------

Every source has a versioned ``describe()``: its method, its parameters and,
for data-based sources, a SHA-256 fingerprint of the reference data (and of
the whole panel for joint members). Reference arrays are copied and made
read-only when a source is built, and row sources re-verify the fingerprint
before generating.

Results record the source description at each point and the per-trial
``consumed`` and ``extended`` counts. ``rows(p, r)`` regenerates a generated
prefix from the seed and source. For distributions it uses the same packed
parameters as the trial and calls ``cpy_distribution_fill``, a loop over
``cpy_input_next``. A trace returns its complete recorded array even when the
trial used only part of it.
