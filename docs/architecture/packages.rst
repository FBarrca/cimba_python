Packages and dependencies
=========================

PyCimba is one library in one process. Its packages are named after
their responsibility, and each has a narrow job. This page describes each one
and the dependency rules between them.

.. contents::
   :local:
   :depth: 1

Public and internal
-------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Public (stable)
     - ``cimba`` (the facade), ``cimba.inputs``,
       ``cimba.solvers``, ``cimba.optimize``, ``cimba.random`` and
       ``cimba.diagrams``.
   * - Deprecated
     - ``cimba.analysis`` through 0.12.
   * - Internal
     - ``cimba.modeling``, ``cimba.schema``, ``cimba.layout``,
       ``cimba.compiler``, ``cimba.engine``, ``cimba.experiments``,
       ``cimba.results``. Their names say what they do; their contents may
       change between releases.
   * - Native
     - ``libcimba_py`` links the Cimba C engine and the sources under
       ``cimba/native`` into one shared library with no Python linkage.

There are no underscore-prefixed modules: the test suite rejects them. Every
module lives in a package whose name states its role.

.. _arch-pkg-cimba:

``cimba``: the facade
---------------------

Re-exports the modeling vocabulary (``Model``, field types, entities,
decorators, verbs), ``Experiment``/``Window``, ``Results``/``Samples``/
``Signal`` and the ``inputs`` and ``random`` subpackages. ``Experiment`` and
``Window`` load on first access, keeping Numba out of standalone sample
statistics. The facade also provides four host utilities ``engine_version``,
``set_engine_log_level``, ``cache_info`` and ``clear_cache``.

.. _arch-pkg-modeling:

``cimba.modeling``: the modeling language
-----------------------------------------

What users write *with*: the ``Model`` base class, the field markers
(``Param``, ``Output``, ``Ref``, ``Input``, ``Series``, ``IndexedInput``), the entity
classes, the decorators and the verb stubs. On the host these are
declarations and configuration only. Entity objects carry configuration
(``capacity``, ``captured``), decorators tag methods with a role, and verb
stubs raise ``NotInCompiledCode``. ``Model.__setattr__`` validates
assignments at the line where they happen, and ``Sweep`` values live here.
``declarations.py`` resolves inherited annotations for assignment and schema
construction. It caches successful resolutions. A forward reference can
therefore resolve after its target class is defined.

It imports no JIT and no native code. Its meaning inside a trial is given by
the compiler.

.. _arch-pkg-inputs:

``cimba.inputs``: the input-modeling catalogue
----------------------------------------------

This package describes where the inputs to a simulation come from.

* Source types include ``DistributionSource``, ``TraceSource``,
  ``GeneratedRows``, ``ScenarioSource``, ``PredictionSource`` and
  ``PredictionTrace``. The source protocols are ``Source`` and ``RowSource``.
* The four primary sources are ``dist.*``, ``trace``, ``generated`` and ``sklearn``.
* ``trace_rng`` derives stable streams and ``row_source`` defines custom
  sources.
* Every source provides a versioned ``describe()``. Recorded data and
  converted models have SHA-256 fingerprints.

Built-in sources subclass their supported field types so assignments
type-check. The package uses NumPy and has no JIT or native code.
``predictions.py`` delegates loading the optional ONNX Runtime C library
to ``engine.onnx`` when binding a fitted estimator.
The compiler never imports ``cimba.inputs``,
so compiled code is independent of the bound sources.

.. _arch-pkg-solvers:

``cimba.solvers``: problems solved during a trial
-------------------------------------------------

``highs`` turns a Pyomo model into the decorator of a solver method.

* ``pyomo.py`` reads the model. It expresses every cost, bound and matrix
  entry as an affine function of the mutable parameters and rejects what
  isn't linear. It is imported only when ``highs`` is called.
* ``problem.py`` holds the result in a form that doesn't depend on Pyomo,
  builds the arrays for the native code and maps names and indices to
  positions.

``engine.highs`` loads the optional HiGHS library and owns the native problem.

.. _arch-pkg-schema:

``cimba.schema``: the logical model
-----------------------------------

Two frozen descriptions, built from Python objects by reflection:

``ClassSchema.of(cls)``
   Per class, and cached: every field with its kind, value type, default,
   series step and origin, indexed size and optionality, plus processes (with copies and
   priority), hooks, predicates, events and functions (with their annotated
   signatures), gathered through the class hierarchy. ``slots`` fixes the
   dispatch-table order so subclasses stay compatible with their bases.

``Assembly.of(root)``
   Per experiment: a snapshot of the configured tree. It holds every static
   instance with its canonical label, schema and resolved field values
   (entities materialized, lists frozen), plus an object → instance index.
   This is where configuration errors are found and reported as
   ``ModelDefinitionError`` with the instance path.

.. _arch-pkg-layout:

``cimba.layout``: the physical plan
-----------------------------------

Turns logical descriptions into memory:

``RecordLayout.of(schema)``
   The C-compatible record (a NumPy structured dtype) for one class. It
   starts with a pointer to the class's dispatch table, then holds one member
   per field: scalars, a fixed-size ``InputSlot`` per input, an entity handle,
   a pointer per child or reference, and a pointer plus length per list or
   array.
   Distinct classes get distinct record types, even when their fields
   coincide.

``TrialImageLayout.of(assembly)``
   Where every instance's record sits inside one trial's memory block, after
   the trial header, where static arrays keep their elements after the
   records, the parameters and variables of each solver, and the total block size.

.. _arch-pkg-compiler:

``cimba.compiler``: per-class native code
-----------------------------------------

Compiles each model **class** once and never looks at instances or sources.

* **Views** (``views.py``): Numba record types for model records. Child and
  reference fields become typed pointer loads, ``Ref | None`` becomes an
  optional, and lists become (pointer, length) views with bounds checks.
  Dereferencing a missing reference abandons the trial instead of crashing.
  Assigning a ``Ref`` field stores the pointer; a subclass's handle converts
  to its base's, any other class is a lowering error.
* **Arrays** (``arrays.py``): ``cb.Array`` fields as views of their record
  words, with checked ``getitem``, ``setitem``, ``len`` and iteration (see
  :ref:`arch-native-arrays`).
* **Solvers** (``solvers.py``): methods with ``@cb.solvers.highs``. They are
  virtual like a ``@function``. The entry point begins the call, runs the
  method and solves. Names are resolved against the problem while compiling and
  indices are checked at run time.
* **Handles.** ``handles.py`` registers methods on records. The overloads
  live in ``queues.py``, ``resources.py``, ``inputs.py``, ``observations.py``
  and ``processes.py``. Numba checks the model's types before emitting a
  native call. Putting a ``Ship`` into a ``Store[Part]`` is a typing error.
* **Functions** (``functions.py``): ``@function`` support. It derives each
  function's signature from its annotations (its entry point puts every
  class's implementation behind the same C calling convention), and lowers ``view.f(args)`` to an indirect call through
  the record's dispatch table. Calls are typed under a private key, so a
  function named like an entity method (``get``, ``level``) can't shadow it.
* **Spawning** (``spawning.py``): typing and lowering for
  ``cb.spawn(ModelClass, ...)``, which checks keyword fields against the
  schema at compile time.
* **Classes.** ``classes.py`` caches complete classes by their Python model
  type. Each class owns its dispatch table and the libraries behind its
  entries. A helper that embeds a spawned class's address retains that
  class through the helper's Numba library.
* **Entries.** ``entries.py`` emits the engine's entry points alongside
  the nopython methods. They call the typed implementations directly.
  ``numba_compat.py`` manages code generation, environments and exception
  reporting. It is the only module that imports ``numba.core``.
* **Shared code.** ``inheritance.py`` checks inherited methods against
  the fields and dispatch slots that they actually use. Passing ``self``
  to a helper or reading an array with a class-specific error message
  requires separate code. ``closures.py`` can lower a family of generated
  callbacks once when captured scalars are used only as checked indices
  or scalar arguments to known calls. Each entry supplies its own values.
  Literal-dependent operations and control flow keep separate specializations.
* **Native calls.** ``calls.py`` checks public argument names, defaults and
  types before emitting a native call. ``draws.py`` registers the random
  functions, including overloads for sequence arguments.

.. _arch-pkg-engine:

``cimba.engine``: the native boundary (Python side)
---------------------------------------------------

* ``library.py`` loads ``libcimba_py`` with ``ctypes`` and checks the ABI
  version and the sizes of the input slot and trial header.
* ``abi.py`` holds NumPy dtypes and numeric tags mirroring ``abi.h``.
* ``signatures.py`` gives the loader, Numba and LLVM a common set of
  function types. ``symbols.py`` registers the addresses with llvmlite.
* ``runtime.py`` runs blocks with the GIL released, seeds input slots,
  owns pending captures and replays packed distributions in bulk.

.. _arch-pkg-experiments:

``cimba.experiments``: design, binding, running
-----------------------------------------------

Ordinary runs, focused selections, structural sweeps and optimizer batches
use a common execution path.

* ``run.py`` defines ``Experiment``, selects original trial coordinates,
  derives seeds and groups points by tree. ``settings.py`` holds ``Window``
  and the shared exceptions.
* ``design.py`` expands sweep axes or candidate decisions into columns and
  exposes read-only point bindings.
* ``snapshot.py`` owns the assembly, plan, prepared code and row cache.
  ``plan.py`` builds the initial record image and relative references.
  ``descriptors.py`` validates observations and constructs native tables.
* ``inputs.py`` resolves sources, stream names and lengths. ``rows.py``
  schedules chunks and caches rows by bytes across the experiment.
* ``execution.py`` prepares ONNX sessions and HiGHS instances and coordinates native calls and timing.
  ``bindings.py`` initializes blocks at their final addresses, owns prediction
  logs and checks that replays used their whole recording.
  ``retries.py`` extends exhausted slots and reruns contiguous ranges.
* ``collect.py`` writes outputs to their destination cells, detaches
  replay information and constructs immutable results.

``cimba.optimize``: simulation optimization
-------------------------------------------

This package searches parameter values using the experiment runner. It
handles the search and its statistical stages without compiling model code
or calling the native library directly:

* ``space.py`` reads decision domains from field annotations, converts solver
  coordinates to parameter values, and creates explicit design points.
* ``study.py`` evaluates candidates on common seeds and caches their objective
  samples. It applies failure policies, checks the budget, calls progress
  callbacks and builds batch reports. After search, it selects among finalists
  and estimates the choice on independent seeds.
* ``de.py`` validates DE settings, creates the initial population, and calls
  SciPy with a vectorized objective. Its internal ``search`` method sends a
  whole generation to the study's evaluator.
* ``outcome.py`` defines the immutable estimates, candidate evaluations,
  finalist comparisons and report tables returned to the caller.

The solver interface is internal. The public API currently exposes only
differential evolution.

.. _arch-pkg-results:

``cimba.results``: immutable outcomes
-------------------------------------

``Results`` maps model objects to ``Samples``, ``InputRecord`` and
``Signal``. Result arrays are read-only and the returned data hold no
native trial pointers. ``results.samples`` reduces finite values over
replications with NumPy. Both point estimates and paired changes use the
same variance calculation. An interval request imports ``scipy.special``
to invert the Student's t distribution. The optimizer uses these methods
for batches and finalists. It has no dependency on the analysis namespace.

.. _arch-pkg-analysis:

``cimba.analysis`` (deprecated)
-------------------------------

Through 0.12, ``summary`` and ``compare`` project the core reports onto
the old interval fields. ``check_input`` loads its dependencies on demand.
The entire module and the statsmodels dependency retire in 0.13.
Applications can inspect generated data directly.

.. _arch-pkg-random:

``cimba.random``: model-internal draws
--------------------------------------

Distribution functions usable in compiled code, overloaded onto the engine's
per-trial default random stream. On the host they raise.

.. _arch-pkg-diagrams:

``cimba.diagrams``: structure diagrams
--------------------------------------

Draws configured models without compiling them. It builds a non-strict
``Assembly`` (unbound sources are allowed), then:

* ``structure(model)`` turns the instance tree into a graph of ownership and
  references;
* ``process_graph(model)`` (``processes.py``) parses each process, event and
  hook with ``ast`` and resolves attribute chains against the configured
  objects. It follows children, references, list items, aliases, helper
  functions and the keyword arguments of ``cb.spawn``, which bind a spawned
  class's references and inputs.

Both produce a renderer-neutral ``Graph`` (``graph.py``) that emits Mermaid
or Graphviz DOT. The package depends only on ``modeling`` and ``schema``.

The dependency graph
--------------------

.. code-block:: text

   cimba (facade) ──► modeling, results, inputs, solvers, random
                  ··► experiments, optimize, analysis         (lazy)

   optimize    ──► experiments, results, schema, modeling, inputs, scipy
   experiments ──► compiler, layout, schema, inputs, modeling, results, engine
   compiler    ──► layout, schema, modeling, engine          (never inputs/experiments/results)
   layout      ──► schema, modeling, engine.abi
   schema      ──► modeling, inputs
   inputs      ──► modeling, engine.onnx                      (field types and optional inference)
   solvers     ──► modeling, engine.abi, engine.highs         (pyomo on use)
   analysis    ──► inputs, results, experiments.inputs
   results     ──► inputs.sources, inputs.predictions, features
   diagrams    ──► schema, modeling
   random      ──► engine
   engine      ──► (nothing in cimba)

Rules enforced by the test suite (``tests/test_architecture.py``):

* ``inputs``, ``modeling``, ``schema``, ``layout``, ``results`` and
  ``analysis`` import no ``numba``, ``llvmlite`` or ``ctypes``. They are pure
  and fast to import and test.
* ``compiler`` imports nothing from ``inputs``, ``experiments`` or
  ``results``, and never an ``Assembly``. Compiled code is a function of the
  class alone.
* Only ``compiler/numba_compat.py`` imports ``numba.core``.
* No implementation module imports the deprecated ``cimba.analysis``.
  The facade retains access during the 0.12 transition.
* No module name starts with an underscore.
* Every name in the Windows export list exists in the native library.
* ``optimize`` imports no ``numba``, ``llvmlite``, ``ctypes``,
  ``multiprocessing`` or ``subprocess``. Other packages do not import
  ``optimize``, except for the facade that exposes its public names.
* Only ``optimize`` imports SciPy at module level. Intervals and diagnostics
  load optional dependencies inside the calling function.
  Core simulations and sample statistics run without either dependency.
