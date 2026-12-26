The native runtime
==================

The trial scheduler and model operations run in one C shared library,
``libcimba_py``. It has no Python C-API dependency, so a single wheel serves
every supported CPython version on a platform. Python reaches it two ways:

* the **host** (``cimba.engine``) uses ``ctypes`` to run blocks, seed
  input slots, release captures and prediction logs, set log flags and
  read versions.
* **compiled model code** calls verbs directly. ``cimba.engine.symbols``
  registers each native symbol's address with llvmlite, and Numba emits
  plain C calls to it. Workers never call the Python C API. They evaluate
  ONNX graphs directly as described in :doc:`inputs`.

.. contents::
   :local:
   :depth: 1

.. _arch-native-engine:

The Cimba engine
----------------

Asbjørn M. Bonvik wrote the `Cimba C engine <https://github.com/ambonvik/cimba>`_.
PyCimba includes it as a Git submodule and links it statically into
``libcimba_py``. PyCimba uses the following engine features.

* **stackful coroutines** with hand-written assembly context switches (hence
  NASM) for x86-64 and arm64, so a process can block at any call depth;
* the **event queue** and simulated clock;
* the **entities**: buffers (``Container``), object queues (``Store``),
  priority queues (``PriorityStore``), conditions and datasets, with their
  time-weighted statistics, and the waiting-room and holding machinery that
  ``Resource`` builds on (see :ref:`arch-native-resource`);
* the random number generator behind ``cimba.random``;
* **parallel trial execution** (``cimba_run``) over a pool of worker threads,
  with all engine state thread-local;
* **trial abandonment**: an engine error calls ``cimba_trial_abandon``, which
  unwinds the trial and runs a registered cleanup callback, so a failing
  trial never takes the process down.

.. _arch-native-trial:

Running a trial
---------------

``cpy_run(blocks, count, block_size, workers)`` hands every trial block to
``cimba_run``. The engine calls ``run_trial`` in ``trial.c`` for each block.
The runner gets the model's layout and callback addresses from the shared
tables in its trial descriptor. The bundled engine creates one bookkeeping
object per worker using ``cimba_thread_hooks_set``. Each worker reuses the
process and entity pointer tables while the descriptor stays the same.
Every trial starts with fresh state and creates its own processes and
entities. The worker releases the pointer tables when the descriptor
changes or the worker exits.

1. The runner reads the descriptor from the block header and registers
   the cleanup callback.
2. It initializes the event queue and seeds the random stream.
3. It creates the entities, writes their handles into the owning records
   and subscribes the :ref:`observing conditions <arch-native-observers>`.
4. It runs the ``on_start`` hooks and starts each process copy with its
   callback, record pointer and priority.
5. Recording opens after warmup. With no warmup it opens immediately,
   before the first process runs. A finite window schedules recording to
   stop at ``warmup + duration`` and stops all processes after cooldown.
6. The event loop runs until the queue is empty.
7. The runner invokes ``on_end`` on static models first, then on spawned
   models still alive.
8. It transfers the sample buffers of captured entities to the trial header.
9. It stops any remaining processes, frees model resources, unsubscribes
   observers and destroys entities. It then releases input histories,
   closes the random stream and event queue, and sets the status to OK.

Abandonment and cleanup
~~~~~~~~~~~~~~~~~~~~~~~

Every trial registers ``abandoned_trial`` as its cleanup callback. If model
code triggers an engine error, such as a null reference, a bad index or
an invalid schedule, the engine unwinds and calls it. The callback first
checks the input slots of static and spawned models. An exhausted input
with the ``extend`` policy requests a retry. Other errors mark the trial
as failed and preserve the reason.

The callback releases model resources, unsubscribes observers and frees
any partially transferred captures. It also releases input histories
and the random stream. The engine then
tears down the registered entities and event queue.

.. mermaid::

   stateDiagram-v2
     direction LR
     [*] --> PENDING
     PENDING --> RUNNING: cpy_run
     RUNNING --> OK: event loop done (or end_trial), on_end ran
     RUNNING --> FAILED: engine error or input "fail"
     RUNNING --> EXHAUSTED: input "extend" ran out
     EXHAUSTED --> RUNNING: host extends the requested binding, reruns
     OK --> [*]
     FAILED --> [*]

``trial.c`` holds the active trial on the heap until cleanup completes.
``spawn.c`` tracks processes and model records. ``retirement.c`` defers
destruction of finished processes. ``observers.c`` unsubscribes relays while
the observed entities still exist. On success ``entities.c`` destroys the
entities. On abandonment the engine registry owns their destruction.

Recording and capture ownership
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``capture.c`` starts and stops histories for captured stores and priority
stores. All queues keep live state and signal their observers. Resources
and containers also need histories for summary statistics, and datasets
reset when the measurement window opens.

After callbacks finish, the host needs the values and, for time series,
the timestamps. The runtime moves these buffers into the header's capture
table and leaves the engine's datasets empty for teardown. The header owns
the table from the first transfer. If the trial is abandoned, its cleanup
releases the table. Otherwise ``CaptureBatch`` copies the requested series
into NumPy and releases each table once, including on an exception.

For repeated runs the host remembers the smallest observed sample count
for each captured queue across the group. The next run can reserve that
much space using the engine's usual growth increments. Longer histories
still grow. A failed trial clears the hint. Only the counts persist.

.. _arch-native-observers:

Observing conditions
~~~~~~~~~~~~~~~~~~~~

The descriptor's observation table lists (condition, observed entity)
pairs, as indices into the entity table, built from
``Condition(observe=...)`` and checked against the model tree on the host.
The engine's mechanism for this is the observer list of a resource guard:
``cmb_resourceguard_register(subject, observer)`` forwards every signal of
the subject guard to the observer as one ``cmb_resourceguard_signal``. That
call looks at the observer's front waiter only, so a condition whose waiters
have different predicates would leave a true one behind a false one. The
runner therefore registers a **relay** guard per observation: its queue holds
one permanent entry whose demand function calls ``cmb_condition_signal`` (which
evaluates every waiter, exactly as ``Condition.signal()``) and declines the
grant. A relay is registered on the resource's guard, or on both the front
and rear guards of a store or container, so puts and gets both signal. It
uses only the engine's public guard API and is unregistered and terminated
before the entities are destroyed, on both the normal and the abandonment
path, so observer tags never outlive a trial.

Spawned models
~~~~~~~~~~~~~~

``cpy_model_allocate`` gives a spawned model a zeroed record from the heap,
tracked in a per-trial list and stamped with its class's dispatch table.
``cpy_model_input_bind`` re-seeds cloned input slots.
``cpy_model_start`` runs the new model's ``on_start`` hooks and schedules its
processes at the current time. ``cpy_model_release`` stops its processes and
marks it released. All spawned records are freed when the trial ends, so a
reference to a released model never dangles within the trial.

**Retiring finished processes.** The engine's process exit and destroy make
sure no pending event can reach a process by sweeping the whole event queue
for it. With a process per entity in flight, the queue holds an event per
live process, so these sweeps made each exit linear in the live processes
and a trial quadratic. Without changing the engine, spawned processes skip
them where they can't find anything:

* every wakeup the sweeps look for is scheduled at the time it is scheduled
  from, so it runs before the clock moves on. A finished process's stack goes
  back to the engine at once, but its struct is kept until the clock has
  passed its retirement and then freed without the sweeps; until then a stale
  wakeup finds a finished process, which every handler checks;
* the exit sweeps cancel pending interrupts, resumes and preemptions. Model
  code and ``resource.c`` schedule these through ``cpy_process_interrupt``
  and ``cpy_process_resume``, which note the time. A process that finishes
  holding nothing, waiting for nothing and awaited by none, when none was
  scheduled at this time, ends its coroutine directly; any other exit goes
  through ``cmb_process_exit``.

.. _arch-native-arrays:

Array storage
~~~~~~~~~~~~~

A ``cb.Array`` field is two words in the record: the address of its element
buffer and its length. The record stays fixed-size per class; where the
elements live depends on the instance:

* **Static models.** The trial image reserves the elements after the
  records (``TrialImageLayout``), sized for the longest option of a swept
  length. The host writes each trial's address, length and initial values
  into the block, so every trial starts from the configured contents, an
  input-extension rerun restores them with the block, and nothing is
  allocated or freed natively.
* **Spawned models.** ``cpy_model_array(record, offset, length, size,
  initial, label)``, called by the spawn right after ``cpy_model_allocate``,
  allocates a zeroed buffer (or copies the class default's values), writes
  its address and length into the record and links it to the model's node.
  A negative length fails the trial. ``cpy_model_release`` frees the
  model's buffers at once and sets their length to -1, since nothing of a
  released model runs again. The node teardown that frees records at trial
  end, on the normal and the abandonment path, frees any buffer still
  linked. Each buffer is therefore freed exactly once per trial.

Compiled code holds an array as the address of its two words, not as a copy
of them, so every access reads the current buffer and length: a view kept
across ``release`` sees length -1 and can't reach freed memory. Each index is
compared with the length as a signed value. A miss calls
``cpy_array_index_fail``, which fails the trial with the field, index and
length, or says that the model was released.

References are pointers in the record, 0 for ``None``. A reference to an
entity points at the handle member of the owning record, so compiled code
types it as that entity and loads the handle through it, as it would from
the field itself. Assigning one in
compiled code stores the new pointer; a required reference is never 0 once
the model is bound or spawned, and an optional value is checked before it is
stored there (``cpy_reference_fail``).

.. _arch-native-inputs:

The input runtime
-----------------

``inputs.c`` serves ``next()``, ``now()``, ``at(t)`` and indexed reads.
It handles row replay, bounds checks, time buckets, history and exhaustion.
The compiler inlines ``remaining()`` using the slot's cursor and length.
``distributions.c`` implements the per-slot random stream and 27 samplers.
See :doc:`inputs` for the semantics.

.. _arch-native-verbs:

``verbs.c`` and ``nbshim.c``: what model code calls
---------------------------------------------------

Thin C functions that give compiled code a stable, typed entry point into
the engine:

* typed store operations: ``int`` and ``float`` payloads are bit-packed into
  the engine's pointer-sized items, and model payloads are record pointers;
* priority-store tickets (``enqueue``, ``position``, ``cancel``);
* conditions whose demand function calls a compiled predicate through the
  class dispatch table;
* scheduled events that call a compiled event method with its record;
* process handles, timers, interrupts and status;
* buffer, resource and dataset statistics; the ``cimba.random`` draws;
  logging with user flags; ``cpy_end_trial``.

.. _arch-native-turns:

``turn.c``: serving requests in order
-------------------------------------

The engine grants a waiting process by taking it off the guard's queue and
scheduling its wakeup at the current time. Until the wakeup runs, the units
look free, so another process running at the same instant could take them. The
engine's own classes prevent this by making a newcomer wait while a grant is
pending. ``Container``, ``FractionalContainer``, ``Store`` and
``PriorityStore`` use them directly.

``Resource`` hands out several units to requests with explicit ranks, so it
has to know how much was granted to whom. A **turn** is one request's place in
line, kept on the waiting process's stack:

* A request may take only the units that no request ahead of it needs. Ahead
  are those of higher rank and, at equal rank, those made earlier, whether
  still queued or granted and about to wake.
* The guard's demand function is the grant hook. When it returns true, the
  turn joins a thread-local list of grants and reserves the amount it wants
  until its process resumes.
* A holdable tag marks the process while it has a grant. If the process is
  stopped before it wakes, the engine calls the tag's ``drop``, which ends the
  reservation and signals the guard for the next request. An interrupted or
  timed-out process does the same when it resumes.

.. _arch-native-resource:

``resource.c``: Resource
------------------------

``Resource`` is implemented here rather than in the engine, so that request
priorities, first come, first served across partial waits and a changing
capacity need no change to the vendored engine. The engine stays at its
pinned commit, unmodified. The acquire, preempt and release algorithms, the
holders queue and the histories follow the engine's ``cmb_resourcepool``, so
models get the same results as on it, except that requests are served in turn
(see :ref:`arch-native-turns`) and a partially served one keeps its place.

It uses these engine extension points, all present in the unmodified engine:

* **The waiting room is a** ``cmb_resourceguard``. Instead of calling
  ``cmb_resourceguard_wait``, a turn enqueues into the guard's hashheap
  itself, with the request's own rank (explicit or the process priority),
  the request's sequence number, and a key that contains it. It registers the ``RESOURCE`` awaitable the engine
  expects and suspends. From then on the engine treats the entry as any
  guarded wait: ``cmb_resourceguard_signal`` grants the front request with a
  wakeup at the process priority, an interrupt or a stop removes it, and
  ``priority_set`` re-ranks it. Every wait gets a fresh key, with the top
  bit set so it never collides with the engine's own keys, so a stale grant
  from an earlier wait is discarded by the engine's key check. The guard's
  observer list is the hook for signalling a ``Condition``.
* **The holdable interface** (``cmi_holdable``). A process carries the
  resource's holdable tag on its resource list while it holds units *or*
  waits there. The engine calls ``drop`` when a holder exits or is stopped,
  and ``reprio`` from ``priority_set`` after it has re-ranked the waiting
  entry: ``reprio`` re-ranks a holding that tracks the process priority and
  puts an explicitly ranked waiting entry back at its own rank.
* **Process interrupts** for preemption: a victim loses its holding, its
  waits are cancelled (``cmi_process_cancel_awaiteds``), and it gets
  ``CMB_PROCESS_PREEMPTED`` via ``cmb_process_interrupt`` at its own
  priority.
* **The memory registry**, as for ``FractionalContainer``, so an abandoned
  trial tears the resource down like the engine's own objects.

Every release, grant and capacity change signals the guard, so a
``Condition`` observing the resource (see :ref:`arch-native-observers`)
sees each change through the guard's observer list.

**Acquire any.** ``cpy_resource_acquire_any(handles, count, ranked,
rank)`` takes one unit from whichever member grants first, without engine
changes. ``handles[i]`` is the address of member *i*'s handle, the record
member that holds its resource pointer. For a tuple, compiled code puts
these addresses in a stack array. A ``list[cb.Ref[cb.Resource]]`` already
is such an array: its pointer table, which the host writes with the address
of each referenced handle (see :ref:`arch-native-arrays`). So it is passed
as it is, with its length at run time: no copy and no limit on the number
of members. Handles are written when the trial starts and destroyed when it
ends, so they are valid for the whole call. A zero count fails the trial.

* If a member has a unit free for this request, it takes one from the first
  such member at once.
  Only a request that registered a wait needs to settle outstanding tags.
  This includes a request that lost a grant before it woke up.
* Otherwise it enqueues one entry into *every* member's guard, all with the
  same rank, place and key (a fresh key from the same sequence as
  ``acquire``, so ``acquire`` and ``acquire_any`` requests are ordered
  first come, first served together), registers one ``RESOURCE`` awaitable
  per member with that key, and suspends. A listed duplicate gets no second
  entry.
* The entries' demand function is the **grant hook**. The engine calls it
  from ``cmb_resourceguard_signal`` on the front entry and, when it returns
  true, dequeues the entry and schedules the wakeup. Before returning true,
  the hook reserves the unit, records the granting member and removes the request's entries and
  awaitables from every other member. From then on the engine sees one
  ordinary granted guarded wait, so a second member can never grant it, and
  the engine's key check discards the wakeup if the grant goes stale.
* Interrupts, stops and preemption remove the remaining entries through the
  engine's ``cmi_process_cancel_awaiteds``, as for any guarded wait. On
  resumption the call cleans up any entry still queued (a timer resumes it
  directly), and on a signal other than success or cancellation it signals
  every member, passing on a grant that may have been pending.
* ``priority_set`` re-ranks every member's entry through the engine, and
  each member's ``reprio`` puts an explicitly ranked entry back, because the
  entry's context starts with a ``struct cpy_turn``, as for ``acquire``.
* On success it takes the unit as an ordinary holding of the granting member,
  ranked by the request. If a higher-ranked request took the unit between the
  grant and the wakeup, it looks again and waits again at the same place.

.. _arch-native-solver:

Solving a problem inside a trial
--------------------------------

``highs.c`` runs the problem behind a solver method. HiGHS is optional,
so ``cimba.engine.highs`` finds its library and passes the addresses of the
functions; ``libcimba_py`` doesn't link against it.

* **Shared and private data.** All trials read one description of the
  problem: the matrix structure and a sparse affine map from parameters to
  costs, bounds and matrix entries. Each trial block holds a
  ``cpy_solver_state`` for every model with a solver method. It has the
  parameters, the values from the last solve and the number of the last call.
  A plan carries that number, so reading an outdated plan can be detected.
* **One HiGHS instance per worker.** They are created before the trials
  start and stay with the problem for later runs. HiGHS uses one thread,
  because the trials already run in parallel.
* **Same results on any worker.** The first solve in a trial passes the
  whole problem, which clears what an earlier trial left behind. Later solves
  send only the numbers that depend on parameters and start from the previous
  basis.
* **Its own stack.** Branch and bound overflows the stack of a simulation
  process. Each worker therefore solves on a separate 8 MB coroutine stack
  with a guard page, and restores the caller afterwards so the process can
  still wait.
* **Failures.** A trial fails only after HiGHS has returned, so the jump out
  of the trial never crosses C++ frames.

The ABI
-------

``abi.h`` defines the trial header, input slot and descriptor tables.
``cimba.engine.abi`` mirrors them as NumPy dtypes. A compiled test checks
sizes, alignments, offsets, field widths and numeric tags. The queue
reservation uses the same word that stores a container's initial level.
Both names refer to the same offset. ABI 9 passes the estimator kind and
optional feature labels when creating the native ONNX model. The Python
owner keeps the UTF-8 labels alive alongside the graph. The compiled
array call distinguishes probability requests from general vector reads.
ABI 10 stores this distinction and the requested output type in two
adjacent 32-bit fields in the prediction header. Replay compares the
entire header byte for byte, so the layout avoids implicit padding.
Workers format diagnostic messages only on failed requests.
ABI 11 adds the solver functions and ``cpy_solver_state``.
ABI 12 replaces ``cimba_threads_use`` with ``cimba_threads_set``, following
Cimba 3.1.

The loader checks the ABI version and input-slot and trial-header sizes
before binding the functions in ``cimba.engine.signatures``. Tests verify
that these functions are exported in ``cimba.def`` for Windows and Linux and that
every listed name exists in the built library. Linux CI reads the debug
information in the compiled library to check each return type and argument
against the Python declarations, including integer widths and signedness.

On Linux the linker uses the same export list to drop unused engine
routines and their thread-local buffers. The x86-64 engine uses static
thread-local storage. Libraries loaded after Python starts share a small
reserve for this storage, including the OpenMP runtimes that some machine
learning packages load.

Building
--------

``meson.build`` compiles the engine submodule as a static library and links
it with the runtime sources under ``src/cimba/native`` into
``libcimba_py``. The runtime follows the engine's link-time optimization
setting, including its toolchain checks. Wheels are built with
``cibuildwheel`` for Linux x86_64 and
aarch64, Windows AMD64 (clang-cl) and macOS arm64, with the library included in the
package directory where ``cimba.engine.library`` finds it.

The package requires Numba 0.68 or newer. The development lock uses
Numba 0.68.1 and llvmlite 0.50.0. CI checks binary dependency resolution
for Python 3.10 through 3.14 on all four targets, using glibc 2.28 on
Linux and macOS 12 on Apple Silicon. The separate check for the optional
ONNX Runtime wheels uses macOS 14 on Apple Silicon.
