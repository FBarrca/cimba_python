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
4. **Explicit horizons.** Finite windows and dense case IDs supply a
   horizon. An external generator serving a sequence or an unbounded
   series requires a length. Every finite source has an exhaustion policy.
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
     - In the trial, by ``distributions.c``, one draw per new position
     - Per slot, seeded from trial seed ⊕ hash(tag or path)
     - Never
   * - trace
     - The recorded array, shared read-only by all trials
     - None
     - Yes: ``fail``, ``wrap`` or ``end_trial``
   * - resample, external generator
     - On the host, one row per distinct request
     - ``trace_rng(trial seed, tag or path)``
     - Fixed or extended on demand for prefix-stable sources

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

A joint external scenario is one request for all columns. It accepts a
matrix per seed or a batch in (replication, position, column) order. After
shape and finiteness checks, each cached row owns contiguous storage in
(column, position) order. Native member slots point to column offsets in
that storage. The budget counts each joint row once, including unused
columns. The provider and its training data stay on the host.

Why not resample inside the trial? Block, joint and model-based resampling
need structure (blocks, shared indices, fitted AR models) that is natural in
NumPy and awkward in compiled trial code. Generating rows outside the trial
and replaying them inside keeps both sides simple, and the results are exact
and reproducible either way. Distributions are the one kind of source drawn
inside the trial: they're cheap, infinite and need no data.

The input slot
--------------

Every ``Input``, ``Series`` and ``IndexedInput`` field occupies a fixed-size ``InputSlot`` in its
model's record:

.. literalinclude:: ../../src/cimba/native/abi.h
   :language: c
   :start-at: typedef struct cpy_input_slot {
   :end-at: } cpy_input_slot;

A distribution slot may own a history. A finite row can request extension.
These two kinds share storage for the history capacity or required row
length. Similarly, a trial header stores a retry request on exhaustion and
an error message on failure. The status identifies which one to read.

The compiler exposes a typed opaque handle whose access kind determines
which operations are legal. ``next()``, ``now()``, ``at(t)`` and ``x[i]``
lower to ``cpy_input_next``, ``cpy_series_now``, ``cpy_series_at`` and
``cpy_indexed_get``. ``remaining()`` reads slot fields directly. The compiled code is
identical whatever source is bound. After the call, the handle checks the
slot's status. Anything other than OK abandons the trial, and the runner
reads the slot to decide what happened.

Streams
-------

A distribution slot's ``stream_state`` is seeded on the host, when the block
is bound, from the trial seed XOR a hash of its tag. A tag of ``None``
selects the input's canonical path. Empty tags are invalid. The
generator is a 256-bit-state PRNG private to ``distributions.c``, so
input streams never interact with the engine's default stream (used by
``cimba.random``) or with each other.

Row sources are seeded by ``trace_rng(trial_seed, tag)``. A missing tag selects the input's
path or the first bound member's path for an external scenario group. For members of a ``bootstrap.joint``
panel, the generator draws stationary indices once for each requested
stream, seed and length in the batch. It gathers the requested columns and
discards the indices. Diagnostics use the same generated columns for
marginal checks and correlations.

Spawned models receive a *copy* of their spawner's slot.
``cpy_model_input_bind`` (in ``spawn.c``) re-seeds it from the trial seed and a
per-trial spawn counter, and resets its cursor and history. The destination
field supplies its own time step, origin or case bound. A spawned
distribution input gets its own deterministic stream, independent of worker
scheduling. A spawned row input replays the same row from its start.

Time buckets and case indices
-----------------------------

A series maps time to bucket ``floor((t - origin) / step)``. An indexed
field validates an integer against its declared size. Both share the same
native positional reader.

* for **rows**, bucket *k* is ``data[k]``, and the cursor records the
  highest bucket read plus one (reported as ``consumed``);
* for **distributions**, buckets are drawn in order and remembered in the
  slot's ``history``. Reading bucket 10 first draws buckets 0–10, so bucket
  *k* has the same value however the model accesses it, and ``at()`` can look
  back.

When the window is finite, the host computes the number of buckets it
needs, ``ceil((warmup + duration + cooldown − origin) / step)``, and
uses at least one position when inferring the horizon. Indexed fields
supply their declared size. An explicit scenario length wins, so a wrapping
period or length-sensitive forecast is preserved. Ordinary ``"fail"`` traces
shorter than a finite series window are rejected at experiment construction.
A realized prefix is checked at read time instead.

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
     - Clear the event queue and leave the current process or dispatcher
       callback. A dispatcher stop returns to a protected callback boundary.
       The remaining ``on_end`` hooks run and the trial succeeds.
   * - ``extend``
     - Set status *exhausted*. The trial is abandoned with status
       ``EXHAUSTED``, to be rerun.

After a native call, ``experiments.retries`` handles trials that requested
an extension.

1. The trial header identifies the original binding and required position.
   A spawned clone retains this ordinal when the native handle is copied.
2. The runner grows only the failing binding, to twice its previous length
   or to the required position, whichever is larger. Its seed and stream are
   unchanged. The ceiling is ``max_length`` or the larger of the initial
   length and ``inputs.DEFAULT_MAX_LENGTH``. A read above it fails.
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

Results retain per-point descriptions and per-trial ``consumed`` and
``extended`` counts. A generated input replays with its original stream,
seed and generation length, including any extension. A wrapping source
repeats its original period. For distributions, ``cpy_distribution_fill``
uses the same packed sampler as the trial. With ``record=True`` replay
uses retained numeric rows and makes no generator call.

``prefix(p, r)`` always returns the positional prefix. ``rows(p, r)``
retains the full array for a trace. ``realization(p, r)`` returns a
fingerprinted prefix as a trace for another experiment.
