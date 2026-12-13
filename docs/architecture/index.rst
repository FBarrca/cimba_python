Architecture
============

This section explains how PyCimba is built: what each part is
responsible for, how a model class becomes native code, how input data
reaches a running trial, and which design decisions hold it all together. You
don't need any of this to *use* the library. It's for contributors, for the
curious, and for anyone who wants to know why the API looks the way it does.

In one sentence: PyCimba is **a compiler for model classes, an
input-modeling layer, and a native trial runner, all in one library and one
process**. There are no services, no plugins and no background processes.

The system in layers
--------------------

The picture has too many parts to read at once, so we look at it three ways.
First, the whole system as layers. Each layer uses the ones below it. The
two orange boxes are the **input-modeling pillar**: ``cimba.inputs`` on the
Python side and ``inputs.c`` and ``distributions.c`` in the native runtime.

.. raw:: html
   :file: ../static/diagrams/layers.svg.html

.. rst-class:: cdiag-caption

   Click any box to jump to its description. The dashed boxes are your code.

**Your code** declares model classes, configures objects (sweeps, sources,
captures), defines experiments and supplies observed data.

**The public API** is small. ``cimba`` re-exports the modeling vocabulary and
the experiment and results types. ``cimba.inputs`` is the catalogue of
sources. ``Samples`` handles statistics. ``cimba.random`` and ``cimba.diagrams``
cover in-model randomness and structure.

**The model core** is pure Python: ``modeling`` defines the
language, ``schema`` describes classes and configured trees, ``layout`` turns
them into C-compatible memory layouts, and ``results`` holds outcomes.

**Compile & run** is where Python meets native code: ``compiler``
turns each class into native callbacks with Numba, ``experiments`` binds
configured objects to trial memory and runs them, and ``engine`` is the single
``ctypes`` boundary.

**The native runtime** is one C library, ``libcimba_py``. The trial runner
in ``trial.c`` coordinates the Cimba engine, the input runtime and the
modules that own entities, spawned models, subscriptions and captures.
Compiled methods call the native operations listed in ``engine.signatures``.

.. _two-paths-that-meet-in-experiments:

How experiments combine code and data
-------------------------------------

The compiler reads the schema of each **model class**. Each configured
**object** has a place in the experiment's trial layout. Input sources
enter through ``cimba.inputs``. The experiment brings these three paths
together when it prepares and binds the selected trials.

.. raw:: html
   :file: ../static/diagrams/pipeline.svg.html

**Compiled code depends only on classes**. The host binds structure,
parameter values and input sources at run time. :doc:`pipeline` walks
through each step.

.. _zooming-into-the-input-pillar:

How sources feed an input
-------------------------

Distributions and prepared rows can feed all three field kinds.

.. raw:: html
   :file: ../static/diagrams/input_pillar.svg.html

The trial draws from distributions and replays recorded traces directly.
Python generates bootstrap and external scenario rows. Trials that request the
same source, stream, seed and length share a row. The native runtime in
``inputs.c`` enforces bounds and exhaustion policies. Each distribution
uses the native samplers in ``distributions.c``. You can compare sources
without changing or recompiling the model. :doc:`inputs` has the details.

An ``Input`` can also ask for a prediction based on the trial's current
state. The worker evaluates the fitted model converted by ``inputs.sklearn``
or answers from a recorded realization.

Reading order
-------------

.. list-table::
   :widths: 30 70

   * - :doc:`packages`
     - Each package's responsibility and the enforced dependency rules.
   * - :doc:`pipeline`
     - From class to native callbacks, from objects to trial memory, and
       what happens inside ``run()``.
   * - :doc:`inputs`
     - The input runtime: slots, streams, series buckets, row generation,
       exhaustion and extension, provenance.
   * - :doc:`native`
     - The C library: trial lifecycle, abandonment, spawned models,
       captures, the ABI and the ``ctypes``/Numba boundaries.
   * - :doc:`principles`
     - Principles, invariants and the decisions behind them, with the
       alternatives that were rejected.

To read the source in dependency order, follow the packages bottom-up:
``modeling → inputs → schema → layout → compiler → experiments → results →
optimize``.

.. toctree::
   :hidden:

   packages
   pipeline
   inputs
   native
   principles
