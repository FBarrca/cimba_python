From classes to trials
======================

This page follows a model from its class definition to native trials and
back to results.

Compile classes, bind instances
-------------------------------

The organizing rule of the implementation:

   **Compiled code is a function of a model class. Everything about a
   particular configured model (its structure, values and input sources) is
   data, bound into memory at run time.**

That rule is why you can rewire a network, resize a list, sweep a parameter
or swap a trace for a generated path without recompiling. It's also why errors in
model code are reported per class and method, and why the compiler has no
access to instances or sources (a rule enforced by the test suite).

The class path
--------------

1. **Schema.** ``ClassSchema.of(cls)`` reads the class's annotations and
   decorated methods through its whole hierarchy and produces a frozen
   description: fields with kinds and types, processes with copies and
   priorities, hooks, predicates and events. It is cached per class.

2. **Record layout.** ``RecordLayout.of(schema)`` turns the fields into a
   C-compatible record, a NumPy structured dtype:

   .. code-block:: text

      Record for class StockingFacility
      ┌───────────────────────────────────────────────┐
      │ class_descriptor*   → dispatch table (events, │  first member of every record
      │                        predicates, functions) │
      │ network*            Ref["MultiEchelon…"]      │  pointer
      │ node                int64                     │  Param
      │ upstream*           Ref | None                │  pointer (may be 0)
      │ base_stock          float64                   │  Param
      │ …                                             │
      │ on_hand             float64                   │  plain field
      │ service_level       float64                   │  Output
      │ orders              → store handle            │  entity (filled by entities.c)
      │ demand              InputSlot (fixed size)    │  Series
      └───────────────────────────────────────────────┘

   A subclass's record contains all of its base class's fields, so code that
   sees a record through the base class reads the same field names.

3. **Views and handles.** The compiler registers the record type with Numba
   as a *view*: attribute access compiles to a load or store at a fixed
   offset. Child and reference fields compile to typed pointer loads, with a
   null check that abandons the trial. Optional references become Numba
   optionals. Lists become bounds-checked (pointer, length) views. A NumPy
   dtype title tags each single-pointer entity handle without taking space
   in the record. Arrays and inputs both compile to pointers to their slots
   in the record. The Numba type determines the element type and which
   operations are available.
   This lets Numba resolve ``put``, ``get``, ``next`` and ``now`` without
   claiming methods on models or arrays with similarly named fields.

4. **Compile.** ``compiler.ensure(schema)`` uses Numba's nopython pipeline
   for processes, hooks, predicates, events and functions. It checks each
   method separately and emits the new code and its native entry points
   together in one LLVM library for the class. The engine calls only the
   entry points. LLVM can discard a method body after inlining it into
   those entries. Classes with no new code need no library.
   The compiler lock covers the cache lookup through
   publication of a complete ``CompiledClass``. A ``ModelCompileError``
   identifies the failing method, file and line.

5. **Dispatch.** A subclass keeps the inherited positions in
   ``ClassSchema.slots`` and appends any new slots. A call to ``view.f(x)``
   loads the actual record's table and calls the entry in the slot for
   ``f``. This lets a caller typed against a base class use an override.
   The compiler can reuse an inherited caller across selected alternatives
   when it can prove that every access uses compatible types, offsets,
   slots and default arguments.

Prepared experiments keep their compiled classes alive across
``clear_cache()``. A callback that can spawn a model needs that model's
tables too. The compiler ties those dependencies to the Numba library
that embeds each address and marks it as process-local. Numeric array
defaults are constants in the compiled module.

The instance path
-----------------

1. **Assembly.** When you create an ``Experiment``, ``Assembly.of(root)``
   walks the configured tree and takes a snapshot: every static instance
   with its canonical label (``network.facilities[2]``), its schema and its
   resolved field values. Entities are materialized, lists frozen, sweeps
   and sources recorded as values. This is where missing parameters or
   sources, dangling references and reused instances are reported.

2. **Trial image layout.** ``TrialImageLayout.of(assembly)`` places every
   instance's record inside one contiguous **trial block**:

   .. code-block:: text

      One block per trial (a run allocates an array of equal-size blocks)
      ┌─────────────────────────────────────────────────────────────┐ +0
      │ TrialHeader: seed · trial index · window · status ·         │
      │              error[256] · capture* · descriptor*            │
      ├─────────────────────────────────────────────────────────────┤
      │ record  network                  (root)                     │
      │ record  network.facilities[0]    SourceFacility             │
      │ record  network.facilities[1]    StockingFacility           │
      │ …                                                           │
      ├─────────────────────────────────────────────────────────────┤
      │ elements of the static models' cb.Array fields              │
      └─────────────────────────────────────────────────────────────┘
      Shared, read-only, per run:
        trial descriptor → entity, process, hook and input tables
        class dispatch tables · input row buffers · trace arrays
      Per trial, on the side:
        spawned model records (freed when the trial ends) and their
        arrays (freed on release or when the trial ends)

3. **Design.** ``Design.of(assembly)`` finds every sweep, including sweeps
   inside distribution parameters, sweeps of sources and structural sweeps
   (of child models, references and lists), and expands them into design
   points. Fixed bindings live in one ordered mapping. A column per varied
   field supplies its value at each point. The read-only ``point.bindings``
   view combines them. The optimizer uses the same representation.

4. **Structural options.** When a child model, a reference or a list is
   swept, the full assembly lists every option (labelled ``store.policy#0``,
   ``#1`` …, and ``pool.servers#i[j]`` for owned list items) for design
   expansion, and checks each reference option against it. The experiment
   then groups design points by the options they select and, at
   construction, builds one assembly and layout per group with
   ``Assembly.of(root, picks=...)``, where the option is simply
   ``store.policy``. References are resolved against that tree, so a
   dangling one fails before any trial runs, naming its design point.
   Each group keeps its destination rows in the result. A focused selection
   like ``only(trials=[5, 0, 5])`` has three destinations, even when two
   rows come from the same trial.

5. **Preparation.** A ``TrialPlan`` holds the layout, input requirements,
   observations and locations of varying fields. On first use, the selected
   tree compiles its classes and takes entity settings, including the capture
   mask. The ``PreparedTree`` owns the compiled code, read-only descriptor
   tables and an initial image of the header and records. References to
   other records and array elements are still offsets within a block.

Inside ``run()``
----------------

.. code-block:: text

   main thread (Python)                                   worker threads (C)
   ────────────────────                                   ──────────────────
   select original trial coordinates and resolve seeds
   allocate final result columns
   for each tree and replication chunk within input_memory
     prepare the tree on first use
     fetch initial rows by source, stream, seed and length
     allocate blocks and broadcast the initial image
     bind values, references, lists and inputs at final addresses
     cpy_run(blocks, n, size, workers) via ctypes, GIL released ──►  per trial:
                                                                      create entities
                                                                      on_start hooks
                                                                      start processes
                                                                      window events
                                                                      event loop ⇄ model code
                                                                           ⇄ verbs / inputs.c
                                                                      on_end hooks
                                                                      transfer histories
                                                                      tear down, status = OK
                                                                    on engine error:
                                                                      abandon, record reason,
                                                                      reclaim everything
     while any trials need longer rows
       grow the requested row within its bound and verify its prefix
       reset and rerun contiguous ranges of affected blocks
     detach captures and write completed cells to final columns
   mask failures and freeze Results

The same flow as a sequence diagram:

.. mermaid::

   sequenceDiagram
     participant U as your code
     participant E as experiments
     participant C as compiler
     participant I as cimba.inputs
     participant N as libcimba_py
     U->>E: Experiment(model, ...).run()
     E->>E: select seeds and allocate result columns
     loop each selected tree and replication chunk
       opt first preparation of this tree
         E->>C: ensure(ClassSchema) per class
         C-->>E: CompiledClass (cached)
       end
       E->>I: generate missing rows
       I-->>E: rows for requested streams and seeds
       E->>E: allocate and bind trial blocks
       E->>N: cpy_run(blocks, workers), GIL released
       N-->>E: statuses, outputs, cursors, captures
       loop while trials need longer rows
         E->>I: generate(rngs, 2 × length)
         E->>N: reset and rerun affected ranges
       end
       E->>E: detach captures and write destination cells
     end
     E-->>U: Results

A few properties fall out of this design:

* **Workers never touch Python.** The block and shared tables contain
  native values and addresses. Workers evaluate ONNX graphs through the
  runtime's C API.
* **Stable coordinates.** Explicit seeds take precedence. Common seeding
  derives one ``SeedSequence([seed, replication])`` per replication.
  Independent seeding appends the original point index. Reordering the
  work leaves these seeds intact.
* **Retries preserve successful trials.** Each chunk starts with one host
  call. A retry touches only exhausted blocks, restoring all previously
  extended slots. Each contiguous range adds one native call. A batch
  owner releases outstanding captures even if row generation or copying
  raises an exception.

One generation, one batch
-------------------------

``Optimization`` creates a reusable snapshot of the configured model. The
snapshot keeps its assembly, layout and prepared descriptors, so later
generations only need new candidate bindings and trial blocks.
``Optimization.experiment(values)`` substitutes candidate scalars in the
saved assembly. The caller's model stays untouched. ``Optimum.apply()``
is the explicit operation that writes the chosen values to the model.

SciPy receives a vectorized objective and uses deferred population updates:
all proposals in a generation are evaluated together. The decision space
converts their coordinates to parameter values, rounding integer and stepped
dimensions before the study removes duplicates and cache hits. The snapshot
then runs the new candidates and their common replication seeds as one batch.

Scalar fields are assigned to each design point's replication slice. Input
slots are seeded in bulk, and generated rows are reused by source, tag, trial
seed and length. Once results return, the user objective is called on the
whole batch. The search cache keeps its per-trial objective values, failures
and summaries; outputs and captured entity histories are not retained there.

After search, the study reruns finalists together on fresh selection seeds.
It chooses one and runs that candidate again on independent estimation seeds.
Both stages retain requested captures. Memory chunking and input extension
can require more than one native call for a logical batch; every call appears
in the batch report.

Back to Python: results
-----------------------

The collector writes outputs, input cursors, extension counts, failure
details and detached signals to their final positions. Failed or absent
outputs read as ``nan``. Absent models have empty signals, zero input counts
and no source at that point. Calling ``rows(p, r)`` there raises ``KeyError``.

``Results`` is keyed by the original model objects. An input record shares
one frozen description across points that use the same binding. Replay
retains the resolved source, seed, row length and consumption. For
``record=True`` it keeps the numeric rows and releases its reference to
the provider. Dropping an experiment can release its compiled tree and
row cache while the caller continues to replay inputs.
