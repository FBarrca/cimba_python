The input-modeling pillar
=========================

The :doc:`four input sources <../concepts/inputs>` share one binding
mechanism. Applications fit models and choose resampling rules.
``cimba.inputs`` describes the sources, the experiment manages streams
and generated rows, and ``inputs.c`` serves values to running trials.

.. raw:: html
   :file: ../static/diagrams/input_pillar.svg.html

The design goals
----------------

1. **Source-agnostic model code.** Model code says *what* it consumes
   (``self.demand.now()``), never how the values are produced. Changing the
   source changes values only, never compiled code.
2. **Provenance and replay.** PyCimba fingerprints traces. For generated
   inputs it records the generator name, supplied metadata and stream.
   Recording the rows also allows replay without the generator.
3. **Synchronized randomness.** Distributions and generators derive streams
   from the trial seed and a path or tag. One input's consumption never
   shifts another's draws.
4. **Explicit horizons.** Finite windows and dense case IDs supply a
   horizon. An external generator serving a sequence or an unbounded
   series requires a length. Every finite source has an exhaustion policy.
5. **Native workers.** Compiled methods call C directly. ONNX inference
   and the replay of recorded predictions run on each worker.

Where values come from
----------------------

.. list-table::
   :header-rows: 1
   :widths: 23 77
   :class: input-choices

   * - Source
     - How a worker gets a value
   * - ``dist``
     - ``distributions.c`` draws once per new position, with no length limit.
       Each slot uses the trial seed XOR the hash of the tag or path.
   * - ``trace``
     - All trials read the same finite array. Replay uses no random
       stream and supports ``fail``, ``wrap`` and ``end_trial``.
   * - ``generated``
     - The host generates a finite row with ``trace_rng(seed, tag)``
       for each distinct request. Prefix-stable rows can grow on demand.
   * - ``sklearn``
     - During the trial, ``onnx.c`` evaluates features through the
       ONNX Runtime C API. There is no random stream or path length.

For replay, ``InputRecord.realization()`` freezes the consumed prefix of
a distribution, trace or generated path. For a recorded predictor,
``predictions.c`` serves the saved responses and checks each request
against the log. Extra or missing requests fail the trial.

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

When all requests use the same seed sequence and the full batch fits the
budget, the cache also keeps the last assignment of rows to trials.
It generates rows in sorted seed order, then builds an address vector
in trial order, including duplicates. Each vector stays with its row owners.
Common seeds need just one address per replication across all points.
Reuse requires matching requests and the same seeds in the same order.
Evictions and extensions invalidate the assignment. A retry can still
read the original rows pinned by its active chunk.

A joint external scenario is one request for all columns. It accepts a
matrix per seed or a batch in (replication, position, column) order. After
shape and finiteness checks, each cached row owns contiguous storage in
(column, position) order. Native member slots point to column offsets in
that storage. The budget counts each joint row once, including unused
columns. The provider and its training data stay on the host.

Block and joint resampling can prepare all the values in NumPy before
execution. Native distributions draw values as they are consumed.
Conditional predictions depend on trial state, so they cannot share
cached rows even when the seeds match.

The input slot
--------------

Every ``Input``, ``Series`` and ``IndexedInput`` field occupies a fixed-size ``InputSlot`` in its
model's record:

.. literalinclude:: ../../src/cimba/native/abi.h
   :language: c
   :start-at: typedef struct cpy_input_slot {
   :end-at: } cpy_input_slot;

A distribution slot may own a history. A finite row can request extension.
The history capacity and required row length share one word. A predicted
input uses the four words reserved for a distribution's random stream
to hold its model handle, log pointer, spawned stream number and evaluation
count. The input kind determines which fields are active.

The compiler exposes a typed opaque handle whose access kind determines
which operations are legal. ``next()``, ``now()``, ``at(t)`` and ``x[i]``
lower to ``cpy_input_next``, ``cpy_series_now``, ``cpy_series_at`` and
``cpy_indexed_get``. ``remaining()`` reads slot fields directly. The compiled code
is identical for all sources. Ordinary reads report errors in the slot.
The compiled caller then abandons the trial and the runner checks the slot
to decide whether to retry or report a failure. Calls with features run a
prediction and report any failure directly from native code.

Native predictions
------------------

``inputs.sklearn`` converts fitted estimators and pipelines with
``skl2onnx`` using one float32 row of the training width. LightGBM
estimators use the ``onnxmltools`` converter. A native LightGBM
``Booster`` goes through ``onnxmltools`` directly. For a classifier,
PyCimba requests dense probabilities and selects that output.
The source keeps the serialized graph and its settings so the estimator
can be released.

``engine.onnx`` locates the shared library in the optional
ONNX Runtime wheel and passes its versioned C API table to ``onnx.c``.
The PyCimba library has no link-time dependency on ONNX Runtime. Neither
the exporter nor the runtime's Python bindings are involved in a trial.

The source owns the bytes and a native handle. The first session loads
and checks the tensor signature at binding time. Before a native batch,
the host prepares worker buffers and grows the session pool if needed.
All sessions use one thread per operator. The workers parallelize trials.
Small graphs can have a session per worker to reduce contention. By
default the additional sessions together account for at most 16 MiB of
serialized graph data. This estimate excludes the runtime's internal
representation. An explicit ``sessions`` setting overrides the limit.

The worker converts each argument directly into its input tensor.
The first request determines the output shape. Where the signature
permits, the worker binds the output tensor for reuse. The caller can
read a float64 result directly until the worker's next prediction.
Float32 results use a reusable conversion buffer. Inference from a process uses a
separate guarded coroutine stack per worker because inference kernels
can need more stack space than a simulation process. The scheduler
resumes the same process at the same simulation time.

Dropping the last reference to the graph releases its tensors and
sessions. Input records retain the graph's fingerprint.

Requests and replay
-------------------

1. The compiler emits a constant signature describing each argument's
   element type and whether it is an array. At run time it passes one
   word per argument, either the scalar value or the address of the
   array's slot. The worker reads both as sequences of typed elements.
   A scalar has length one. A ``cb.Array`` lends its buffer for the call.
   ``predict`` calls ``cpy_input_predict`` for one value. ``predict_into``
   and ``predict_proba`` call ``cpy_input_fill`` for one vector of the target
   array's length. Ordinary ``fill(array)`` reads a sequence in C.
2. ``predictions.c`` evaluates the graph through ``onnx.c`` or reads
   the next recorded request. It checks the entire result for size,
   finiteness and integer range before writing to the destination.
3. With ``record=True``, a successful request appends an entry to the
   trial's log before writing any destination values. The header records the
   simulation time, spawned binding, operation and sizes. A probability
   flag distinguishes ``predict_proba`` from an equally wide ``predict_into``. The
   output element type prevents a replay from changing storage types. The results
   come first so ``prefix()`` can skip the feature data. One type byte
   per feature and the original packed values follow. This preserves
   integers exactly even when the graph uses float32.
4. A retry resets only the affected trials' logs and reuses their
   allocated space. The host copies each final recording once and
   releases the native buffers when the chunk ends, including on failure.
   The original input counts values returned to all spawned copies.
   The run counts successful graph requests across all attempts.
5. A replay borrows the recorded bytes. It calculates the expected
   entry size from the live arguments and checks the bounds, header
   and features before consuming the result. Unused entries fail an
   otherwise successful trial.

Streams
-------

A distribution slot's ``stream_state`` is seeded on the host, when the block
is bound, from the trial seed XOR a hash of its tag. A tag of ``None``
selects the input's canonical path. Empty tags are invalid. The
generator is a 256-bit-state PRNG private to ``distributions.c``, so
input streams never interact with the engine's default stream (used by
``cimba.random``) or with each other.

Row sources are seeded by ``trace_rng(trial_seed, tag)``. A missing tag selects the input's
path or the first bound member's path for an external scenario group. All columns
of that group share one request per stream, seed and length. The
application chooses how to generate their joint values.

Spawned models receive a *copy* of their spawner's slot.
``cpy_model_input_bind`` (in ``spawn.c``) re-seeds it from the trial seed and a
per-trial spawn counter, and resets its cursor and history. The destination
field supplies its own time step, origin or case bound. A spawned
distribution input gets its own deterministic stream, independent of worker
scheduling. A spawned row input replays the same row from its start.

.. _series-boundaries:

Time buckets and case indices
-----------------------------

A series maps time to bucket ``floor((t - origin) / step)``. An indexed
field validates an integer against its declared size. Both share the same
native positional reader. With ``available_after`` set, a series first
checks the release time against the simulation clock. An early read
fails before drawing or extending a row.

The native reader treats times within floating-point roundoff of a bucket
start or release as having reached it. At bucket *k*, it allows
``(8 + k / 2) * epsilon * max(abs(origin), abs(boundary))``, where
``epsilon`` is double-precision machine epsilon. The term in *k* allows
for accumulated rounding from repeated holds. The tolerance is capped
at a millionth of the step and, for a positive delay, a millionth of
that delay. The host applies the bucket boundary rule when counting
rows before a finite window's exclusive end. Use integer time units
for long schedules where clock drift may exceed this cap.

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

Each row slot has a policy for reads beyond its end.

.. list-table::
   :header-rows: 1
   :widths: 18 82
   :class: input-choices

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

For predicted sources a seed alone cannot reconstruct the features.
With ``record=True``, the input record keeps the time, operation,
features, returned values and spawned binding for each successful
prediction. Rebinding that realization replays a response only if the
request matches, including its width. After the run the host also checks
that each successful replay consumed the entire recording.
